"""Iterative refinement of a class's LLM rules with Popper in the loop.

Round 0 makes the class's first predicates and runs Popper on them. Each later round shows the
LLM the current predicates (with their coverage on the train split), Popper's search log and
result, and the train molecules the learned rule misclassifies. The LLM keeps, modifies, drops
or adds predicates, and Popper runs again. The loop stops after ``--max_rounds`` LLM rounds or
once the chosen F1 reaches ``--target_f1``.

Two modes:

- ``--library L`` (a clean run): round 0 is one generation call, as in
  ``generate_auxiliary_rules``, with reuse candidates from ``L``. After the last round, the round
  with the best validation F1 is copied into ``L`` (programs, ``class_map.json``,
  ``hypotheses.json``), so the next class can reuse its predicates. Classes run in
  ``sort_labels`` order; one already in ``L``'s class map is skipped.
- ``--base_library B``: round 0 takes the class's predicates from ``B``, which also supplies the
  reuse candidates. Nothing is written to ``B``.

A round's library holds copies of reference-library programs plus the class's own programs,
whose names the reference library lacks. A new program under a reference name gets
``<name>_<class id>``, so publishing never overwrites a program.

Everything is written under ``<out_dir>/<class head>/``:

- ``problems/``: the class's exs.pl (copied from ``--problem_dir``) and the BK of every round,
  so the shared problem tree is not touched.
- ``it<k>/``: round k's library (``programs/``, ``class_map.json``, ``hypotheses.json``), the
  Popper run (``popper/``), ``prompt.md`` (written before the LLM call), ``answer.json`` and
  ``llm_exchange.md`` (prompts plus the parsed answer) and ``round.json`` (scores, coverage,
  misclassified examples).
- ``summary.json``: one entry per round; ``selected`` marks the best one.

Rerunning the same command resumes: finished rounds are loaded from ``round.json``, and a stored
``answer.json`` is used instead of a new LLM call. Two runs must not share one ``--library``.

Usage (in WSL, through .wslvenv):
    python -m chebILP.predicate_generation.refine_rules --version 251 \\
        --labels_file data/refine_classes.txt \\
        --library data/llm_generated_rules/opus-refined-116 \\
        --out_dir data/refinement/opus-refined-116 --model claude-opus-5-5 --max_rounds 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict

from chebILP.evaluation.clingo_eval import run_ilp_validation_clingo
from chebILP.ilp_classifier import learn_chebi_classes
from chebILP.ilp_path_manager import (
    class_head,
    get_aux_class_map_path,
    get_aux_programs_dir,
    get_bk_path,
    get_exs_path,
)
from chebILP.predicate_generation.auxiliary_generation import (
    NewItem,
    format_candidates,
    format_parents,
)
from chebILP.predicate_generation.auxiliary_predicates import (
    load_class_map,
    sanitize_predicate_name,
    set_class_predicates,
)
from chebILP.predicate_generation.auxiliary_rules import (
    SHARED_OWNER,
    RuleProgram,
    add_rule_to_library,
    analyze_hypothesis,
    aux_rule_path,
    invalidate_definition_index,
    load_class_hypothesis,
    load_class_rules,
    parse_rule_program,
    resolve_rule_dependencies,
    rule_program_error,
    save_class_hypothesis,
    static_rule_errors,
)
from chebILP.predicate_generation.generate_auxiliary_rules import (
    RuleGenerator,
    RuleSelection,
    _apply_renames,
    _new_rule_renames,
)
from chebILP.predicate_generation.llm_client import structured_completion
from chebILP.preprocessing.base_problem_builder import SPLITS, ILPProblemBuilder
from chebILP.preprocessing.chebi.fg_matching import is_fg_seed_name
from chebILP.preprocessing.registry import add_dataset_arguments, dataset_from_args
from chebILP.prolog_bk import qlf_path
from chebILP.utils import add_class_arguments, resolve_classes

_GROUNDING_TIMEOUT = 120.0


class Refinement(BaseModel):
    """The model's answer for one refinement round."""

    model_config = ConfigDict(extra="forbid")

    keep: list[str]
    reuse: list[int]
    new: list[NewItem]
    hypothesis: str


REFINE_CONTRACT = """\
Answer with a single JSON object:
- "keep": names of current auxiliary predicates to keep UNCHANGED.
- "reuse": library candidate numbers you are reusing, as integers (empty list if none).
- "new": one entry per new predicate AND per modified predicate, each with "name" (snake_case),
  "description" (one short line) and "program" (clause text only — one {noun}-level head plus
  any helper clauses). To modify a current predicate, give its exact current name; the new
  program replaces the old one everywhere (also inside predicates that build on it).
- "hypothesis": one rule `{head} :- ...` that defines the class as a plain conjunction of the
  background and auxiliary predicates (no aggregates, negation or arithmetic here;
  {hypothesis_note}).
A current predicate that is neither in "keep" nor redefined in "new" is dropped."""


def f1_score(s: dict | None) -> float | None:
    if not s:
        return None
    d = 2 * s["TP"] + s["FP"] + s["FN"]
    return 2 * s["TP"] / d if d else 0.0


def _fmt_score(s: dict | None) -> str:
    if not s:
        return "no rule"
    return (
        f"F1 {f1_score(s):.3f} (TP {s['TP']}, FP {s['FP']}, TN {s['TN']}, FN {s['FN']})"
    )


def _read(path) -> str | None:
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return f.read()


def _stems(lib) -> set[str]:
    d = get_aux_programs_dir(base_dir=lib)
    return (
        {f[:-3] for f in os.listdir(d) if f.endswith(".pl")}
        if os.path.isdir(d)
        else set()
    )


def select_round(rounds: list[dict]) -> dict:
    """Best validation F1; ties go to the higher train F1, then to the earlier round."""
    return max(
        rounds,
        key=lambda r: (
            -1 if r["validation_f1"] is None else r["validation_f1"],
            -1 if r["train_f1"] is None else r["train_f1"],
            -r["round"],
        ),
    )


def popper_trajectory(run_log: str, limit: int = 8) -> list[dict]:
    """The "New best hypothesis" steps Popper printed, last ``limit`` of them."""
    if not os.path.exists(run_log):
        return []
    with open(run_log, encoding="utf-8", errors="replace") as f:
        lines = [
            re.sub(r"^\[[^\]]*\] \[stderr\] ", "", ln.rstrip("\n"))
            for ln in f
            if "[stderr]" in ln
        ]
    steps, i = [], 0
    while i < len(lines):
        if lines[i].endswith("New best hypothesis:"):
            time_s = lines[i].split("s ", 1)[0]
            score = lines[i + 1].split(" ", 1)[1] if i + 1 < len(lines) else ""
            clauses = []
            j = i + 2
            while j < len(lines) and "****" not in lines[j]:
                clauses.append(
                    lines[j].split(" ", 1)[1] if " " in lines[j] else lines[j]
                )
                j += 1
            steps.append(
                {"time": time_s, "score": score, "program": "\n".join(clauses)}
            )
            i = j
        else:
            i += 1
    return steps[-limit:]


class ClassRefiner:
    """Runs the LLM -> Popper loop for one class."""

    def __init__(self, args, dataset, retriever):
        self.args = args
        self.dataset = dataset
        self.retriever = retriever
        # Source of reuse candidates and namespace the class's own programs must not shadow.
        self.ref = args.library or args.base_library

    # --- setup ----------------------------------------------------------------------------

    def setup(self, class_id) -> bool:
        a = self.args
        self.class_id = str(class_id)
        self.head = class_head(class_id)
        self.class_dir = os.path.join(a.out_dir, self.head)
        self.problems = os.path.join(self.class_dir, "problems")
        os.makedirs(self.class_dir, exist_ok=True)

        if a.base_library and not load_class_rules(
            self.class_id, library_dir=a.base_library
        ):
            print(f"  {self.head} has no predicates in {a.base_library}; skipping.")
            return False

        for split in SPLITS:
            dst = get_exs_path(self.class_id, split, base_dir=self.problems)
            if not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy(
                    get_exs_path(self.class_id, split, base_dir=a.problem_dir), dst
                )
        self.builder = ILPProblemBuilder(
            self.dataset,
            problem_dir=self.problems,
            aux_library_dir=None,
            computed_facts=True,
            write_aleph=False,
        )
        if not os.path.exists(qlf_path(self.class_id, self.problems)):
            self.builder.build_bk([self.class_id], compile_workers=1)

        self.generator = RuleGenerator(
            None,
            a.model,
            a.n_predicates,
            a.top_k,
            dataset=self.dataset,
            problem_dir=self.problems,
            computed_facts=True,
            prompt_samples=a.prompt_samples,
            effort=a.effort,
        )
        self.ctx = self.generator.class_context(self.class_id)
        self.info = self.dataset.class_info(self.class_id)
        return True

    def lib(self, k) -> str:
        return os.path.join(self.class_dir, f"it{k}")

    def _write_class_map(self, lib, stems):
        with open(get_aux_class_map_path(base_dir=lib), "w", encoding="utf-8") as f:
            json.dump({self.class_id: stems}, f, indent=2)

    def _copy_program(self, stem, src_lib, dst_lib) -> bool:
        """Copy one program and the library programs it builds on. False if ``stem`` is missing."""
        src = aux_rule_path(stem, src_lib)
        if not os.path.exists(src):
            return False
        with open(src, encoding="utf-8") as f:
            prog = parse_rule_program(f.read(), source_file=src)
        for p in [prog] + resolve_rule_dependencies([prog], src_lib):
            dst = aux_rule_path(p.name, dst_lib)
            if not os.path.exists(dst):
                shutil.copy(p.source_file, dst)
        return True

    def init_round0(self):
        lib = self.lib(0)
        os.makedirs(get_aux_programs_dir(base_dir=lib), exist_ok=True)
        progs = load_class_rules(self.class_id, library_dir=self.args.base_library)
        for p in progs:
            self._copy_program(p.name, self.args.base_library, lib)
        self._write_class_map(lib, [p.name for p in progs])
        hyp = load_class_hypothesis(self.class_id, library_dir=self.args.base_library)
        if hyp is not None:
            save_class_hypothesis(self.class_id, hyp, library_dir=lib)

    # --- Popper + analysis ----------------------------------------------------------------

    def run_popper(self, k) -> dict:
        a, lib = self.args, self.lib(k)
        self.builder.aux_library_dir = lib
        self.builder.build_bk([self.class_id], compile_workers=1)
        results_dir = os.path.join(lib, "popper")
        if os.path.exists(results_dir):
            shutil.rmtree(results_dir)
        os.makedirs(results_dir)
        open(os.path.join(results_dir, "results.json"), "w").close()
        learn_chebi_classes(
            [self.class_id],
            self.problems,
            results_dir,
            timeout=a.timeout,
            max_vars=a.max_vars,
            max_body=a.max_body,
            aux_library_dir=lib,
            nuwls=a.nuwls,
        )
        with open(os.path.join(results_dir, "results.json")) as f:
            lines = [ln for ln in f if ln.strip()]
        if not lines:
            raise RuntimeError(f"Popper wrote no result for {self.head} round {k}")
        return json.loads(lines[-1])

    def analyse(self, k, result) -> dict:
        """Coverage of each predicate and of the LLM hypothesis, and Popper's misclassifications."""
        lib = self.lib(k)
        progs = load_class_rules(self.class_id, library_dir=lib)
        asp = [p for p in progs if not is_fg_seed_name(p.name)]
        deps = resolve_rule_dependencies(asp, lib)
        hyp_entry = load_class_hypothesis(self.class_id, library_dir=lib) or {}
        hyp = hyp_entry.get("hypothesis")
        try:
            ext = self.generator.ground(progs + deps, self.ctx)
        except Exception as e:
            print(f"    grounding the predicates failed: {e}")
            ext = {}
        hyp_ext = None
        if hyp and analyze_hypothesis(hyp) is not None:
            hyp_prog = RuleProgram(
                name=self.head, source=hyp, source_file="<hypothesis>"
            )
            try:
                hyp_ext = self.generator.ground(progs + deps + [hyp_prog], self.ctx)
            except Exception as e:
                print(f"    grounding the LLM hypothesis failed: {e}")

        pos, neg = self.ctx["pos_ids"], self.ctx["neg_ids"] - self.ctx["pos_ids"]
        row = self.dataset.example_row
        fires = {}  # example id -> predicate names firing on its row
        coverage = {}
        for p in progs:
            rows = set(ext.get(p.name, {})) - {SHARED_OWNER}
            hit = {e for e in pos | neg if row(e) in rows}
            coverage[p.name] = {"pos": len(hit & pos), "neg": len(hit & neg)}
            for e in hit:
                fires.setdefault(e, []).append(p.name)

        hyp_score = None
        if hyp_ext is not None:
            fired = {
                ",".join(t) for ts in hyp_ext.get(self.head, {}).values() for t in ts
            }
            hyp_score = {
                "TP": len(fired & pos),
                "FP": len(fired & neg),
                "TN": len(neg - fired),
                "FN": len(pos - fired),
            }

        program = result.get("program")
        if program:
            _, details = run_ilp_validation_clingo(
                self.head,
                program,
                exs_file=get_exs_path(self.class_id, "train", base_dir=self.problems),
                bk_file=get_bk_path(self.class_id, "train", self.problems, lib),
                return_details=True,
            )
            outcome = {d["id"]: d["outcome"] for d in details}
        else:
            outcome = {e: "FN" for e in pos} | {e: "TN" for e in neg}
        by_outcome = {
            o: sorted(e for e, x in outcome.items() if x == o)
            for o in ("TP", "FP", "TN", "FN")
        }
        return {
            "round": k,
            "predicates": [p.name for p in progs],
            "coverage": coverage,
            "hypothesis": hyp,
            "hypothesis_train_score": hyp_score,
            "popper_program": program,
            "train_score": result.get("train_score"),
            "validation_score": result.get("validation_score"),
            "train_f1": f1_score(result.get("train_score")),
            "validation_f1": f1_score(result.get("validation_score")),
            "examples": by_outcome,
            "fires": {e: fires.get(e, []) for e in by_outcome["FP"] + by_outcome["FN"]},
            "trajectory": popper_trajectory(os.path.join(lib, "popper", "run.log")),
        }

    # --- LLM round ------------------------------------------------------------------------

    def _program_text(self, lib, name) -> str:
        with open(aux_rule_path(name, lib), encoding="utf-8") as f:
            return f.read().strip()

    def _examples_block(self, title, ids, fires, n):
        if not ids:
            return f"{title}: none\n"
        lines = [f"{title} ({min(n, len(ids))} of {len(ids)}):"]
        for e in ids[:n]:
            preds = fires.get(e) if fires is not None else None
            tag = (
                f"   [fires: {', '.join(preds) if preds else 'none'}]"
                if fires is not None
                else ""
            )
            lines.append(f"  {self.dataset.describe_example(e)}{tag}")
        return "\n".join(lines) + "\n"

    def build_prompt(self, k, rounds, candidates) -> str:
        a, spec, info = self.args, self.dataset.prompt_spec, self.info
        cur = rounds[-1]
        lib = self.lib(k)
        noun = spec.example_noun
        n_pos, n_neg = (
            len(self.ctx["pos_ids"]),
            len(self.ctx["neg_ids"] - self.ctx["pos_ids"]),
        )

        definition = f"Definition: {info['definition']}\n" if info["definition"] else ""
        siblings = ""
        if info["siblings"]:
            shown = (
                info["siblings"][: spec.max_siblings]
                if spec.max_siblings
                else info["siblings"]
            )
            siblings = (
                spec.sibling_header
                + "\n"
                + "\n".join(
                    f"  - {s['name']} ({s['label']})"
                    + (
                        f": {s['definition'] or 'no definition'}"
                        if spec.relative_definitions
                        else ""
                    )
                    for s in shown
                )
                + "\n"
            )
        computed = (
            f"\nExtra facts available in this mode:\n{spec.computed_predicates}\n"
            if spec.computed_predicates
            else ""
        )

        history = "\n".join(
            f"  round {r['round']}: {len(r['predicates'])} predicates, Popper train "
            f"{_fmt_score(r['train_score'])}; rule: {(r['popper_program'] or 'none').replace(chr(10), ' ')}"
            for r in rounds
        )

        pred_parts = []
        for name in cur["predicates"]:
            c = cur["coverage"].get(name, {"pos": 0, "neg": 0})
            pred_parts.append(
                f"### {name}   [fires on {c['pos']}/{n_pos} positives, {c['neg']}/{n_neg} negatives]\n"
                f"{self._program_text(lib, name)}\n"
            )
        progs = load_class_rules(self.class_id, library_dir=lib)
        deps = resolve_rule_dependencies(
            [p for p in progs if not is_fg_seed_name(p.name)], lib
        )
        dep_str = ""
        if deps:
            dep_str = (
                "Helper predicates the ones above build on (not features themselves; "
                "you may modify them too by name):\n"
                + "\n".join(p.source.strip() for p in deps)
                + "\n"
            )

        hyp_str = "none"
        if cur["hypothesis"]:
            hyp_str = f"{cur['hypothesis']}\n  train {_fmt_score(cur['hypothesis_train_score'])}"

        traj = (
            "\n".join(
                f"  {s['time']}s  {s['score']}\n    "
                + s["program"].replace("\n", "\n    ")
                for s in cur["trajectory"]
            )
            or "  (no hypothesis found)"
        )

        ex, fires = cur["examples"], cur["fires"]
        examples = (
            self._examples_block(
                "False negatives (positives the rule misses)",
                ex["FN"],
                fires,
                a.n_misclassified,
            )
            + self._examples_block(
                "False positives (negatives the rule accepts)",
                ex["FP"],
                fires,
                a.n_misclassified,
            )
            + self._examples_block(
                "Correctly accepted positives", ex["TP"], None, a.n_correct
            )
            + self._examples_block(
                "Correctly rejected negatives", ex["TN"], None, a.n_correct
            )
        )

        contract = REFINE_CONTRACT.format(
            noun=noun,
            head=self.dataset.hypothesis_head(self.class_id),
            hypothesis_note=spec.hypothesis_note or f"head variable A is the {noun}",
        )
        return f"""\
Target class: {info["name"]} ({info["label"]})
{definition}{format_parents(info, spec.relative_definitions)}{siblings}
Background predicates ALREADY available:
{self.dataset.existing_predicates(self.class_id)}
{computed}
We refine the auxiliary predicates for this class over several rounds. In each round, Popper
(an ILP system) learns a class rule from the background predicates and the current auxiliary
predicates, on {n_pos} positive and {n_neg} negative training {noun}s. Popper minimises
description length (misclassified examples + rule size), so it only uses a predicate that pays
off on the training data.

## Rounds so far
{history}

## Current auxiliary predicates (round {k})
{"".join(pred_parts)}
{dep_str}
## Class hypothesis of the last round
{hyp_str}

## Popper's search (successive best hypotheses on the train split)
{traj}

## Popper's final rule
{cur["popper_program"] or "none"}
train {_fmt_score(cur["train_score"])}

## Training {noun}s ({spec.example_format}) under Popper's final rule
{examples}
{format_candidates(candidates)}{self.dataset.candidate_notes(c["name"] for c in candidates)}
Revise the auxiliary predicates so that Popper can learn a rule that separates
"{info["name"]}" from {spec.contrast or f"other {noun}s"}. For each current predicate decide whether
to keep it, modify it or drop it, and add new predicates for properties no predicate covers yet.
Use at most {a.n_predicates} auxiliary predicates in total. Follow the class definition and
generalise: the rule must work on unseen {noun}s, so do not special-case single training
{noun}s. Some errors may be label noise (a {noun} that fits the definition but is not
annotated with the class, or the reverse); do not bend the predicates to fit those.

{contract}
"""

    def _candidates(self, exclude=()) -> list[dict]:
        if self.retriever is None or self.args.top_k <= 0:
            return []
        query = f"{self.info['name']} {self.info['definition'] or ''}"
        return self.retriever.retrieve(
            query, top_k=self.args.top_k, exclude=set(exclude)
        )

    def _ask(self, k, prompt, schema, candidates):
        """Round k's answer: the stored ``answer.json`` if there is one, else a new LLM call."""
        a, lib = self.args, self.lib(k)
        os.makedirs(lib, exist_ok=True)
        # Written before the call, so a failed or refused call still leaves its prompt.
        with open(os.path.join(lib, "prompt.md"), "w", encoding="utf-8") as f:
            f.write(
                f"# Round {k} prompt — {self.info['label']} ({self.info['name']})\n\n"
            )
            f.write(f"- Model: {a.model}\n- Effort: {a.effort or 'default'}\n\n")
            f.write(
                "## System prompt\n\n```\n"
                + self.dataset.prompt_spec.system_prompt
                + "\n```\n\n"
            )
            f.write("## User prompt\n\n```\n" + prompt + "\n```\n")
        answer_path = os.path.join(lib, "answer.json")
        if os.path.exists(answer_path):
            with open(answer_path, encoding="utf-8") as f:
                stored = json.load(f)
            print(f"  round {k}: using stored LLM answer")
            return schema.model_validate(stored["answer"]), stored["candidates"], []
        print(f"  round {k}: asking {a.model}...")
        parsed, _, attempts = structured_completion(
            a.model,
            self.dataset.prompt_spec.system_prompt,
            prompt,
            schema,
            effort=a.effort,
        )
        with open(answer_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "answer": parsed.model_dump(),
                    "candidates": candidates,
                    "attempts": attempts,
                },
                f,
                indent=2,
                default=str,
            )
        return parsed, candidates, attempts

    def generate_round0(self) -> None:
        """Round 0 of a clean run: one generation call, as in ``generate_auxiliary_rules``."""
        candidates = self._candidates()
        prompt = self.generator.build_user_prompt(
            self.class_id, self.info, candidates, self.ctx
        )
        parsed, candidates, attempts = self._ask(0, prompt, RuleSelection, candidates)
        self._apply_answer(0, parsed, candidates, attempts, prompt, current=set())

    def llm_round(self, k, rounds) -> None:
        """Make library ``it<k>`` from ``it<k-1>`` and the LLM's answer."""
        current = set(rounds[-1]["predicates"])
        candidates = self._candidates(exclude=current)
        prompt = self.build_prompt(k - 1, rounds, candidates)
        parsed, candidates, attempts = self._ask(k, prompt, Refinement, candidates)
        self._apply_answer(k, parsed, candidates, attempts, prompt, current)

    def _plan_renames(self, items, lib) -> dict[str, str]:
        """``{name: new name}`` for written predicates that would shadow a reference program."""
        renames = _new_rule_renames(items)
        if not self.ref:
            return renames
        taken = _stems(lib) | _stems(self.ref)
        for item in items:
            name = sanitize_predicate_name(item.name)
            target = renames.get(name, name)
            ref_text = _read(aux_rule_path(target, self.ref))
            if ref_text is None:
                continue
            lib_text = _read(aux_rule_path(target, lib))
            if lib_text is not None and lib_text != ref_text:
                continue  # the class's own program; modified in place
            source = self.generator._source_text(target, item.description, item.program)
            if source.rstrip() + "\n" == ref_text:
                continue
            fresh, i = f"{target}_{self.class_id}", 2
            while fresh in taken:
                fresh, i = f"{target}_{self.class_id}__{i}", i + 1
            taken.add(fresh)
            renames[name] = fresh
        return renames

    def _apply_answer(self, k, parsed, candidates, attempts, prompt, current) -> None:
        """Write library ``it<k>``: the previous round's programs changed as the answer says."""
        lib = self.lib(k)
        prog_dir = get_aux_programs_dir(base_dir=lib)
        if os.path.exists(prog_dir):
            shutil.rmtree(prog_dir)
        if k > 0:
            shutil.copytree(get_aux_programs_dir(base_dir=self.lib(k - 1)), prog_dir)
        else:
            os.makedirs(prog_dir)
        # A resumed round can rebuild the same file names with other contents.
        invalidate_definition_index(lib)

        notes, reused = [], []
        for i in parsed.reuse:
            if 1 <= i <= len(candidates) and candidates[i - 1]["stem"] not in reused:
                stem = candidates[i - 1]["stem"]
                if self._copy_program(stem, self.ref, lib):
                    reused.append(stem)
        renames = self._plan_renames(parsed.new, lib)
        new_items = [
            (renames.get(n, n), n, it)
            for n, it in ((sanitize_predicate_name(it.name), it) for it in parsed.new)
        ]
        redefined = {old for _, old, _ in new_items}
        kept = [
            n
            for n in map(sanitize_predicate_name, getattr(parsed, "keep", []))
            if n in current and n not in redefined
        ]

        # The class's own programs follow a rename, as they would an in-place modification.
        rewritten = []
        for stem in _stems(lib):
            path = aux_rule_path(stem, lib)
            text = _read(path)
            if self.ref and text == _read(aux_rule_path(stem, self.ref)):
                continue
            new_text = _apply_renames(text, renames)
            if new_text != text:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(new_text)
                rewritten.append(path)
                invalidate_definition_index(lib)

        def class_programs(stems):
            self._write_class_map(lib, list(dict.fromkeys(stems)))
            asp = [
                p
                for p in load_class_rules(self.class_id, library_dir=lib)
                if not is_fg_seed_name(p.name)
            ]
            return asp + resolve_rule_dependencies(asp, lib)

        def static_errors(stems):
            return static_rule_errors(
                class_programs(stems), self.generator.static_predicates
            )

        # Errors the old programs and the reuses already have are not blamed on the new ones.
        known_errors = set(static_errors(sorted(current) + reused))

        accepted, originals, renamed_from = [], {}, {}
        for name, old, item in new_items:
            source = self.generator._source_text(
                name, item.description, _apply_renames(item.program, renames)
            )
            prog = parse_rule_program(source, source_file=name)
            if prog is None:
                notes.append(f"rejected {old}: unparseable")
                continue
            if prog.name in accepted:
                continue
            error = rule_program_error(prog.source)
            if error is not None:
                notes.append(f"rejected {old}: clingo error: {error}")
                continue
            path = aux_rule_path(prog.name, lib)
            if os.path.exists(path):
                originals[prog.name] = _read(path)
                with open(path, "w", encoding="utf-8") as f:
                    f.write(source.rstrip() + "\n")
                invalidate_definition_index(lib)
                stem = prog.name
            else:
                stem, _ = add_rule_to_library(
                    source, library_dir=lib, chebi_id=self.class_id
                )
            if stem != old:
                renamed_from[stem] = old
            accepted.append(stem)

        def reject(stem, reason):
            # A rejected new file is removed, so no other program can pull it in as a dependency.
            path = aux_rule_path(stem, lib)
            if stem in originals:
                with open(path, "w", encoding="utf-8") as f:
                    f.write(originals[stem])
            elif os.path.exists(path):
                os.remove(path)
            if stem in renamed_from:
                for p in rewritten:
                    text = _read(p)
                    with open(p, "w", encoding="utf-8") as f:
                        f.write(_apply_renames(text, {stem: renamed_from[stem]}))
            invalidate_definition_index(lib)
            accepted.remove(stem)
            notes.append(f"rejected {stem}: {reason}")

        static = static_errors(kept + reused + accepted)
        for stem in [s for s in accepted if s in static]:
            reject(stem, f"[{static[stem][0]}] {static[stem][1]}")
        if accepted and set(static_errors(kept + reused + accepted)) - known_errors:
            # A kept, reused or helper program is newly flagged: a cycle closes through a new one.
            for stem in list(accepted):
                reject(stem, "the set fails the static checks")
        try:
            self.generator.ground(class_programs(kept + reused + accepted), self.ctx)
        except Exception as e:
            first = (str(e).strip().splitlines() or [type(e).__name__])[0]
            for stem in list(accepted):
                reject(stem, f"rules do not ground together: {first}")
        stems = list(dict.fromkeys(kept + reused + accepted))
        self._write_class_map(lib, stems)
        notes += [
            f"{'modified' if s in originals else 'new'} {s}"
            + (
                f" (written as {renamed_from[s]}; that name is taken)"
                if s in renamed_from
                else ""
            )
            for s in accepted
        ]

        dropped = sorted(current - set(stems))
        hyp_renames = {o: n for o, n in renames.items() if n in accepted}
        hypothesis = _apply_renames(parsed.hypothesis.strip(), hyp_renames) or None
        save_class_hypothesis(
            self.class_id, {"hypothesis": hypothesis}, library_dir=lib
        )
        self._write_exchange(k, prompt, parsed, attempts, kept, reused, notes, dropped)
        print(
            f"  round {k}: kept {kept}, reused {reused}, {'; '.join(notes) or 'no new'}; dropped {dropped}"
        )

    def publish(self, r) -> None:
        """Copy round ``r``'s predicates, their helpers and its hypothesis into ``--library``."""
        lib, dst = self.lib(r["round"]), self.args.library
        stems = load_class_map(lib).get(self.class_id, [])
        progs = load_class_rules(self.class_id, library_dir=lib)
        deps = resolve_rule_dependencies(
            [p for p in progs if not is_fg_seed_name(p.name)], lib
        )
        for p in progs + deps:
            src, out = aux_rule_path(p.name, lib), aux_rule_path(p.name, dst)
            if not os.path.exists(out):
                shutil.copy(src, out)
                if self.retriever is not None:
                    self.retriever.add_entry(
                        {
                            "name": p.name,
                            "description": p.description,
                            "kind": "rule",
                            "stem": p.name,
                        }
                    )
            elif _read(src) != _read(out):
                raise RuntimeError(
                    f"{p.name} differs from the library program of that name"
                )
        entry = {"hypothesis": r["hypothesis"], "refinement_round": r["round"]}
        s = r["hypothesis_train_score"]
        if s:
            entry |= {
                "train_f1": f1_score(s),
                "tp": s["TP"],
                "fp": s["FP"],
                "tn": s["TN"],
                "fn": s["FN"],
                "groundable": True,
            }
        save_class_hypothesis(self.class_id, entry, library_dir=dst)
        # Last, because a class in the class map counts as done.
        set_class_predicates(self.class_id, stems, problem_dir=dst)
        print(f"  saved round {r['round']} ({len(stems)} predicates) to {dst}")

    def _write_exchange(
        self, k, prompt, parsed, attempts, kept, reused, notes, dropped
    ):
        costs = [x["cost"] for x in attempts if x.get("cost") is not None]
        with open(
            os.path.join(self.lib(k), "llm_exchange.md"), "w", encoding="utf-8"
        ) as f:
            f.write(f"# Round {k} — {self.info['label']} ({self.info['name']})\n\n")
            f.write(
                f"- Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n- Model: {self.args.model}\n"
            )
            f.write(f"- Effort: {self.args.effort or 'default'}\n")
            if costs:
                f.write(f"- Cost: ${sum(costs):.4f} across {len(attempts)} call(s)\n")
            f.write(f"- Kept: {kept}\n- Reused: {reused}\n- Dropped: {dropped}\n")
            for n in notes:
                f.write(f"- {n}\n")
            if getattr(parsed, "reasoning", None):
                f.write(f"\n## Model reasoning\n\n{parsed.reasoning}\n")
            f.write("\n## Model output\n\n")
            for item in parsed.new:
                f.write(
                    f"### `{item.name}`\n\n{item.description}\n\n```\n{item.program.strip()}\n```\n\n"
                )
            f.write(
                f"### Class hypothesis\n\n```\n{parsed.hypothesis.strip()}\n```\n\n"
            )
            f.write(
                "## System prompt\n\n```\n"
                + self.dataset.prompt_spec.system_prompt
                + "\n```\n\n"
            )
            f.write("## User prompt\n\n```\n" + prompt + "\n```\n")

    # --- loop -----------------------------------------------------------------------------

    def run(self, class_id) -> list[dict] | None:
        a = self.args
        if not self.setup(class_id):
            return None
        rounds = []
        for k in range(a.max_rounds + 1):
            round_path = os.path.join(self.lib(k), "round.json")
            if os.path.exists(round_path):
                with open(round_path, encoding="utf-8") as f:
                    rounds.append(json.load(f))
            else:
                if k == 0 and a.base_library:
                    self.init_round0()
                elif k == 0:
                    self.generate_round0()
                else:
                    self.llm_round(k, rounds)
                print(f"  round {k}: running Popper ({a.timeout} s)...")
                result = self.run_popper(k)
                rounds.append(self.analyse(k, result))
                with open(round_path, "w", encoding="utf-8") as f:
                    json.dump(rounds[-1], f, indent=2)
            r = rounds[-1]
            print(
                f"  round {k}: train {_fmt_score(r['train_score'])}, "
                f"validation {_fmt_score(r['validation_score'])}"
            )
            score = r["train_f1"] if a.stop_on == "train" else r["validation_f1"]
            if score is not None and score >= a.target_f1:
                print(f"  {a.stop_on} F1 {score:.3f} >= {a.target_f1}; stopping.")
                break
        best = select_round(rounds)
        summary = [
            {
                key: r[key]
                for key in (
                    "round",
                    "predicates",
                    "popper_program",
                    "train_score",
                    "validation_score",
                    "train_f1",
                    "validation_f1",
                    "hypothesis",
                    "hypothesis_train_score",
                )
            }
            | {"selected": r is best}
            for r in rounds
        ]
        with open(
            os.path.join(self.class_dir, "summary.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(summary, f, indent=2)
        if a.library:
            self.publish(best)
        return summary


def main():
    parser = argparse.ArgumentParser(
        description="Refine a class's LLM rules over several LLM -> Popper rounds."
    )
    add_class_arguments(parser)
    add_dataset_arguments(parser)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument(
        "--library",
        help="Clean run: round 0 is generated, and each class's best round (validation F1) is "
        "saved here. Also the source of reuse candidates.",
    )
    start.add_argument(
        "--base_library",
        help="Library holding each class's round-0 predicates; also the source of reuse "
        "candidates. Nothing is saved to it.",
    )
    parser.add_argument(
        "--problem_dir",
        default="data/ilp_problems",
        help="Problem tree whose exs.pl files are copied, so every round uses the same examples.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default="claude-opus-5-5")
    parser.add_argument(
        "--effort", choices=["low", "medium", "high", "xhigh", "max"], default=None
    )
    parser.add_argument(
        "--max_rounds", type=int, default=3, help="LLM refinement rounds after round 0."
    )
    parser.add_argument("--target_f1", type=float, default=1.0)
    parser.add_argument(
        "--stop_on",
        choices=["train", "validation"],
        default="train",
        help="Which F1 --target_f1 applies to. The LLM only ever sees train examples.",
    )
    # Same defaults as generate_auxiliary_rules.
    parser.add_argument(
        "--n_predicates", type=int, default=4, help="Max predicates per round."
    )
    parser.add_argument(
        "--top_k", type=int, default=16, help="Reuse candidates (0: none)."
    )
    parser.add_argument(
        "--prompt_samples",
        type=int,
        default=6,
        help="Positive and negative SMILES in a generated round 0's prompt, each.",
    )
    parser.add_argument(
        "--n_misclassified", type=int, default=10, help="FN and FP shown, each."
    )
    parser.add_argument(
        "--n_correct", type=int, default=3, help="TP and TN shown, each."
    )
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max_vars", type=int, default=6)
    parser.add_argument("--max_body", type=int, default=10)
    parser.add_argument("--nuwls", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    load_dotenv()
    dataset = dataset_from_args(args)
    if args.library:
        os.makedirs(get_aux_programs_dir(base_dir=args.library), exist_ok=True)
    retriever = None
    if args.top_k > 0:
        from chebILP.predicate_generation.predicate_retrieval import (
            HybridPredicateRetriever,
        )

        retriever = HybridPredicateRetriever.from_rule_library(
            base_dir=args.library or args.base_library
        )
    os.makedirs(args.out_dir, exist_ok=True)
    overview_path = os.path.join(args.out_dir, "overview.json")
    overview = {}
    if os.path.exists(overview_path):
        with open(overview_path, encoding="utf-8") as f:
            overview = json.load(f)

    done = set(load_class_map(args.library)) if args.library else set()
    for class_id in dataset.sort_labels(resolve_classes(args)):
        if str(class_id) in done:
            continue
        print(
            f"{dataset.class_label(class_id)} ({dataset.class_info(class_id)['name']})"
        )
        summary = ClassRefiner(args, dataset, retriever).run(class_id)
        if summary:
            overview[str(class_id)] = [
                {
                    "round": r["round"],
                    "train_f1": r["train_f1"],
                    "validation_f1": r["validation_f1"],
                    "selected": r["selected"],
                }
                for r in summary
            ]
            with open(overview_path, "w", encoding="utf-8") as f:
                json.dump(overview, f, indent=2)
    for c, rs in overview.items():
        line = "  ".join(
            f"r{r['round']} {r['train_f1'] or 0:.2f}/{r['validation_f1'] or 0:.2f}"
            + ("*" if r.get("selected") else "")
            for r in rs
        )
        print(f"{c}: {line}   (train/validation F1, * = selected)")


if __name__ == "__main__":
    main()
