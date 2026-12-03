"""Run Aleph on a chebILP training problem, plain or seeded, as a Popper alternative.

The problem's structural Aleph ``.b`` (modes + determinations + train bk) and its ``.f``/``.n``
example files are produced at build time (``ILPProblemBuilder``). Here they are turned into a
runnable program by injecting the learn-time search settings (and, when seeding, a user
refinement graph built from the LLM's class hypothesis), then handed to the vendored engine
``chebILP/aleph/aleph.pl`` via ``run_aleph.pl`` under ``swipl``.

``run_ilp_training_aleph`` returns the same shape as ``run_ilp_training_subprocess`` so
``learn_chebi_classes`` can branch on the tool with no change downstream:
``{"prog_str", "score":[tp,fn,tn,fp], "num_programs", "time_to_best"}``.

The clause-parsing / hypothesis-unit helpers are ported from the ``scripts/_aleph_*`` prototype.
"""

import itertools
import os
import re
import subprocess
from popper.util import MAX_BODY

from chebILP.ilp_path_manager import class_head
from chebILP.ilp_problem import ALEPH_BK_MARKER
from chebILP.prolog_bk import probe_goals

ALEPH_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aleph")
RUN_ALEPH_PL = os.path.join(ALEPH_DIR, "run_aleph.pl")

# Aleph search defaults (from the scripts/_aleph_driver.py prototype). clauselength is mapped
# from the learn-time max_body; searchtime (set below = timeout) is read by run_aleph.pl as the
# total wall budget the run self-terminates within, so it stops cleanly and prints its best
# theory rather than being SIGKILLed on the subprocess timeout.
_DEFAULT_SETTINGS = {"i": 3, "noise": 200, "minpos": 2, "nodes": 50000, "verbosity": 0}
_SUBPROCESS_TIMEOUT_BUFFER = (
    30  # headroom over the internal wall budget for swipl startup + IO
)
_BK_LOAD_FAILED = 3  # exit status of an Aleph run whose BK files do not load
_MAX_SEED_UNITS = (
    6  # above this, seed with the full hypothesis only (avoid 2^n start nodes)
)

_BODY_PRED_RE = re.compile(r"body_pred\(\s*([a-z_][A-Za-z0-9_]*)\s*,\s*(\d+)\s*\)")
_VAR_RE = re.compile(r"^[A-Z_][A-Za-z0-9_]*$")


# ── Prolog-clause parsing (ported from scripts/_aleph_driver.py) ─────────────────────────
def split_conj(text):
    """Split a Prolog conjunction on top-level commas (respecting nested parens)."""
    parts, depth, cur = [], 0, []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        parts.append("".join(cur).strip())
    return parts


def literal_pred(lit):
    return lit.split("(", 1)[0].strip()


def literal_args(lit):
    inside = lit[lit.index("(") + 1 : lit.rindex(")")]
    return split_conj(inside)


def literal_vars(lit):
    return [a for a in literal_args(lit) if _VAR_RE.match(a)]


def clause_head(clause):
    return clause.split(":-", 1)[0].strip()


def clause_body_literals(clause):
    return split_conj(clause.split(":-", 1)[1].strip().rstrip("."))


def head_variables(clause):
    """The variables in a clause's head (the anchor variables an example binds)."""
    return literal_vars(clause_head(clause))


def hypothesis_units(clause, anchor_vars=("A",)):
    """Split a hypothesis body into droppable units, each a list of literal strings.

    A unit is a connected component of the body's non-anchor variables (sharing a variable
    directly or transitively through a link like ``has_bond_to``), together with the literals
    binding those variables back to an anchor (head) variable. A literal mentioning only anchor
    variables is its own unit. Any subset of units stays range-restricted.

    ``anchor_vars`` are the head variables (for a ChEBI class, the single molecule variable
    ``A``); everything else is a body variable that defines connectivity."""
    anchor = set(anchor_vars)
    lits = clause_body_literals(clause)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    lit_atomvars = []
    for lit in lits:
        vs = [v for v in literal_vars(lit) if v not in anchor]
        lit_atomvars.append(vs)
        for v in vs[1:]:
            union(vs[0], v)

    units, index_of = [], {}
    for lit, vs in zip(lits, lit_atomvars):
        if not vs:
            units.append([lit])
            continue
        root = find(vs[0])
        if root not in index_of:
            index_of[root] = len(units)
            units.append([])
        units[index_of[root]].append(lit)
    return units


# ── Runnable-.b assembly ─────────────────────────────────────────────────────────────────
def _dynamic_decls(head_name, head_arity, body_preds):
    """``:- dynamic p/a.`` for the head and every body pred, so a pred declared in the bias
    but with zero facts in bk.pl fails gracefully instead of throwing existence_error in SWI."""
    decls = [f"{head_name}/{head_arity}"] + [f"{n}/{a}" for n, a in sorted(body_preds)]
    return "".join(f":- dynamic {d}.\n" for d in decls)


def _settings_lines(settings):
    return "".join(f":- set({k}, {v}).\n" for k, v in settings.items())


# Integrity constraint: a clause with an empty body is never accepted, but the search still refines
# it. Matches Popper, whose rules need a body literal; clingo cannot ground a bare head.
_NONEMPTY_BODY_CONSTRAINT = "false :- hypothesis(_, true, _).\n"


def _refine_block(head, units, body_preds):
    """User refinement graph: start nodes are every non-empty subset of the hypothesis units
    (the full seed and its generalizations), refined by adding one so-far-unused unary
    qualifier on any existing variable. ``head`` is the seed's head term (e.g. ``chebi_1(A)``
    or ``next_count(A,B)``), used verbatim so the refinement clauses share the seed's variables.
    Ported from _aleph_driver.write_seed_b."""
    start_lines = []
    n = len(units)
    if n > _MAX_SEED_UNITS:
        # Subsets grow as 2^n; for a seed with many disjoint units, fall back to the full
        # seed as the sole start node (still specialised below) rather than 2^n-1 start facts.
        start_lines.append(
            f"refine(false, ({head} :- {', '.join(lit for u in units for lit in u)}))."
        )
    else:
        for r in range(n, 0, -1):  # largest (full seed) first
            for combo in itertools.combinations(range(n), r):
                lits = [lit for i in combo for lit in units[i]]
                start_lines.append(f"refine(false, ({head} :- {', '.join(lits)})).")

    seed_names = {literal_pred(lit) for u in units for lit in u} | {"has_atom"}
    qual = sorted(
        name for (name, ar) in body_preds if ar == 1 and name not in seed_names
    )
    qual_facts = "".join(f"unary_pred({q}).\n" for q in qual)

    return f"""
%% ===== seeded search: LLM-hypothesis start nodes + neighbourhood =====
{qual_facts}
%% start nodes (full hypothesis first, then its generalizations)
{chr(10).join(start_lines)}

%% specialise: add one so-far-unused unary qualifier on any existing variable
refine(({head} :- Body), ({head} :- NewBody)) :-
    body_var(Body, V),
    unary_pred(P),
    Lit =.. [P, V],
    \\+ conj_has(Lit, Body),
    conj_snoc(Body, Lit, NewBody).

body_var(Body, V) :- term_variables(Body, Vs), member(V, Vs).

conj_has(L, (A,_)) :- L == A, !.
conj_has(L, (_,B)) :- !, conj_has(L, B).
conj_has(L, A)     :- L == A.

conj_snoc((A,B), Lit, (A,NB)) :- !, conj_snoc(B, Lit, NB).
conj_snoc(A, Lit, (A,Lit)).
"""


def _assemble_runnable_b(
    structural_b, head_name, head_arity, body_preds, settings, seed_clause
):
    """Inject dynamic decls + settings (+ seed refine graph) into the structural .b text."""
    settings = dict(settings)
    if seed_clause:
        settings["refine"] = "user"
    pre = (
        "\n"
        + _dynamic_decls(head_name, head_arity, body_preds)
        + "\n"
        + _settings_lines(settings)
        + _NONEMPTY_BODY_CONSTRAINT
    )
    anchor = ":- use_module(library(lists)).\n"
    body = structural_b.replace(anchor, anchor + pre, 1)
    if seed_clause:
        units = hypothesis_units(seed_clause, head_variables(seed_clause))
        if units:
            body += _refine_block(clause_head(seed_clause), units, body_preds)
    return body


# ── Output parsing ───────────────────────────────────────────────────────────────────────
def _normalize_clause(clause_text):
    return re.sub(r"\s+", " ", clause_text).strip().rstrip(".") + "."


def parse_aleph_output(text, head_name):
    """Extract the learned program, train score, clause count and time-to-best from the
    run_aleph.pl output. ``head_name`` is the target predicate's name (``chebi_<id>`` for a
    ChEBI class, or e.g. ``zendo`` / ``next_count`` for another problem). Returns the
    run_ilp_training dict shape."""

    def last_num(pat, cast=float):
        vals = re.findall(pat, text)
        return cast(vals[-1]) if vals else None

    num_programs = last_num(r"\[total clauses constructed\] \[(\d+)\]", int)
    if num_programs is None:
        num_programs = last_num(r"\[clauses constructed\] \[(\d+)\]", int)
    time_to_best = last_num(r"=== TIME_TO_BEST: ([\d.]+) s ===")

    head_re = re.escape(head_name) + r"\([^)]*\)"

    # Program: clauses from the final theory section (empty if the run found none).
    prog_str = None
    fi = text.find("=== FINAL THEORY ===")
    if fi != -1:
        seg = text[fi:]
        bodies = re.findall(
            rf"({head_re} :-\s*\n(?:\s+.*\n)*?)(?=\n\[|\n\n|\n{re.escape(head_name)})",
            seg,
        )
        clauses = [_normalize_clause(b) for b in bodies if ":-" in b]
        if clauses:
            prog_str = "\n".join(clauses)
    if prog_str is None:
        # Fallback: the last best-so-far clause, which survives even a search cut short.
        found = re.findall(
            rf"\[found clause\]\s*\n({head_re}[^\[]*?)\n\[pos cover = \d+ neg cover = \d+\]",
            text,
        )
        if found:
            prog_str = _normalize_clause(found[-1])

    # Score: Aleph's [Training set summary] [[TP,FP,FN,TN]] -> Popper's [tp,fn,tn,fp].
    # Only meaningful alongside a program; an empty theory prints an all-negative summary,
    # which would otherwise masquerade as a real (TP=0) score, so drop it like Popper's None.
    score = None
    if prog_str is not None:
        m = re.search(r"\[Training set summary\] \[\[(\d+),(\d+),(\d+),(\d+)\]\]", text)
        if m:
            tp, fp, fn, tn = (int(x) for x in m.groups())
            score = [tp, fn, tn, fp]

    return {
        "prog_str": prog_str,
        "score": score,
        "num_programs": num_programs,
        "time_to_best": time_to_best,
    }


# ── Entry point ──────────────────────────────────────────────────────────────────────────
def run_ilp_training_aleph(
    chebi_id,
    aleph_stem,
    bias_path,
    timeout,
    max_body=MAX_BODY,
    seed_clause=None,
    log_dir=None,
    settings_overrides=None,
    head_name=None,
    head_arity=1,
    run_stem_name=None,
    prolog_bk_files=None,
):
    """Learn one class with Aleph. Mirrors run_ilp_training_subprocess's return contract.

    ``aleph_stem`` is the build-time stem (``get_aleph_stem``); ``<stem>.b/.f/.n`` must exist.
    The runnable .b (settings + optional seed graph injected) is written under ``log_dir/aleph/``,
    and Aleph reads the examples from ``<stem>.f/.n`` in place. With ``prolog_bk_files``
    (see ``chebILP.prolog_bk``), the runnable .b keeps only the header of ``<stem>.b`` and loads
    those files in place of its facts.

    The target defaults to the class's ``class_head`` (``chebi_<id>`` or ``ec_*``, unary), so the CLI
    caller need not change. For another problem (e.g. a minted Zendo/IGGP task), pass the target
    ``head_name``/``head_arity`` explicitly, and ``run_stem_name`` for the run's file basename."""
    from chebILP.ilp_classifier import log_subprocess_output

    if head_name is None:
        head_name = class_head(chebi_id)
        head_arity = 1
    stem_name = run_stem_name if run_stem_name is not None else str(chebi_id)

    with open(bias_path) as f:
        body_preds = {
            (m.group(1), int(m.group(2))) for m in _BODY_PRED_RE.finditer(f.read())
        }
    with open(aleph_stem + ".b") as f:
        if prolog_bk_files:
            header = []
            for line in f:
                header.append(line)
                if line.strip() == ALEPH_BK_MARKER:
                    break
            else:
                raise ValueError(f"{aleph_stem}.b has no '{ALEPH_BK_MARKER}' line")
            # a failed load (e.g. a .qlf of another SWI version) can leave the BK empty with only a
            # warning, so a fact of each file must hold afterwards
            loads = "".join(
                f":- catch(load_files('{p}', []), E, (print_message(error, E), "
                f"halt({_BK_LOAD_FAILED}))).\n"
                for p in prolog_bk_files
            )
            probes = "".join(
                f":- ( catch({g}, _, fail) -> true ; halt({_BK_LOAD_FAILED}) ).\n"
                for g in probe_goals(prolog_bk_files)
            )
            structural_b = "".join(header) + loads + probes
        else:
            structural_b = f.read()

    settings = dict(_DEFAULT_SETTINGS)
    settings["clauselength"] = max_body + 1
    settings["searchtime"] = timeout
    if seed_clause:
        settings["explore"] = "true"
    if settings_overrides:
        settings.update(settings_overrides)

    runnable_b = _assemble_runnable_b(
        structural_b, head_name, head_arity, body_preds, settings, seed_clause
    )

    run_dir = os.path.join(log_dir or ".", "aleph")
    os.makedirs(run_dir, exist_ok=True)
    run_stem = os.path.join(run_dir, stem_name)
    with open(run_stem + ".b", "w") as f:
        f.write(runnable_b)

    swipl_b_stem = os.path.abspath(run_stem).replace("\\", "/")
    swipl_e_stem = os.path.abspath(aleph_stem).replace("\\", "/")
    # run_aleph.pl publishes a wall budget (= timeout, spanning the problem data load) that
    # aleph.pl enforces by polling: discontinue_search stops each search once the budget is spent
    # and the induce loop ends with it, so the run self-terminates near timeout with a printed
    # theory. This matches Popper, whose timeout is a single wall clock started before its data
    # load. The outer cap is then only a safety net for swipl startup + final IO, not a 2x
    # multiplier. (Aleph's own alarm-based searchtime is inert here -- SWI stubs alarm/3.)
    hard_timeout = timeout + _SUBPROCESS_TIMEOUT_BUFFER
    try:
        result = subprocess.run(
            [
                "swipl",
                "-q",
                "-g",
                f"main('{swipl_b_stem}', '{swipl_e_stem}')",
                "-t",
                "halt",
                RUN_ALEPH_PL,
            ],
            capture_output=True,
            text=True,
            cwd=ALEPH_DIR,
            timeout=hard_timeout,
        )
        out = (result.stdout or "") + "\n" + (result.stderr or "")
        if result.returncode == _BK_LOAD_FAILED:
            raise RuntimeError(
                f"Aleph could not load the BK of {run_stem}.b (a .qlf loads only in the "
                f"SWI-Prolog version that wrote it; rerun compile_bk): {out.strip()[-500:]}"
            )
    except FileNotFoundError:
        raise RuntimeError(
            "SWI-Prolog ('swipl') was not found on PATH; Aleph needs it. "
            "Install it from https://www.swi-prolog.org/Download.html."
        ) from None
    except subprocess.TimeoutExpired as e:
        out = (
            (
                (e.stdout or "")
                if isinstance(e.stdout, str)
                else (e.stdout.decode() if e.stdout else "")
            )
            + "\n"
            + (
                (e.stderr or "")
                if isinstance(e.stderr, str)
                else (e.stderr.decode() if e.stderr else "")
            )
        )

    with open(run_stem + ".out", "w") as f:
        f.write(out)
    if log_dir:
        log_subprocess_output(log_dir, f"Aleph training: {run_stem}.b", out)
    return parse_aleph_output(out, head_name)
