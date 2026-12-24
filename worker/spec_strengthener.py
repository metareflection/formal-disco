"""Worker that strengthens weak specifications of verified Dafny programs.

When a program verifies, the initiator/fixer/extender (with `spec_strengthen`
enabled) enqueue a 'strengthen' task pointing at the immutable `dataset/`
snapshot of the verified program. This worker:

  1. Scores the snapshot with SpecDisco (batched non-vacuity + output
     uniqueness, two Dafny calls). Programs with strong specs are marked done
     without any LLM call.
  2. Otherwise, describes the weak methods to the LLM (plus the reasons earlier
     attempts were rejected) and asks for a diff that strengthens their contracts.
     Bodies, proof annotations and new helper declarations may change too; method
     signatures and existing functions/predicates/datatypes may not.
  3. Checks that the candidate parses and resolves, that SpecDisco's G2 check proves
     no precondition narrowing / postcondition retreat, and that the number of
     output-unique methods strictly increases with no new vacuous or unconstrained
     methods. These spec checks only verify injected lemmas, so they do not need
     the candidate's own proofs to go through.
  4. If the candidate verifies: records a 'strengthen' distillation example and a
     new `dataset/` object. The live program object is updated in place only if it
     still holds the snapshot content (an extender may have moved it on).
     If only its proofs fail (GOAL_UNPROVEN): stores it as a new program with a
     'repair' task, so the LLMFixer can finish the proof.

Requires the sibling `specdisco` repo (or SPECDISCO_PATH, or an installed
`specdisco` package). Dafny only.
"""

import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Literal, Optional

from agenda import Agenda, Object, Task, WorkStatus
from code_output_parser import CodeOutputParser
from language import Language, Program, VerificationOutcome
from patch import apply_text_diff, TEXT_DIFF_EXAMPLE, TEXT_BEFORE_EXAMPLE, TEXT_AFTER_EXAMPLE

from . import Worker, _to_langchain_messages
from .limits import DEFAULT_MAX_PROGRAM_TOKENS, program_within_limit

logger = logging.getLogger(__name__)


def ensure_specdisco_importable() -> None:
    """Make `import specdisco` work from an installed package or the sibling repo."""
    try:
        import specdisco  # noqa: F401
        return
    except ImportError:
        pass
    sibling = Path(os.environ.get(
        "SPECDISCO_PATH",
        Path(__file__).resolve().parent.parent.parent / "specdisco",
    ))
    if sibling.is_dir() and str(sibling) not in sys.path:
        sys.path.insert(0, str(sibling))
    try:
        import specdisco  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "SpecStrengthener requires the `specdisco` package (pip install -e ../specdisco, "
            f"a sibling checkout at {sibling}, or SPECDISCO_PATH)."
        ) from exc


class ContractChangeError(ValueError):
    """The candidate changes the program in a way the strengthener does not allow."""


_FROZEN_KINDS = ("function", "predicate", "datatype")


def _normalize(text: str) -> str:
    from language.dafny import _remove_comments
    return re.sub(r"\s+", " ", _remove_comments(text)).strip()


def _signature(d) -> tuple:
    return (
        d.type_params,
        tuple((p.name, re.sub(r"\s+", "", p.type_str)) for p in d.params),
        tuple((p.name, re.sub(r"\s+", "", p.type_str)) for p in d.returns),
    )


def contract_updates(old_source: str, new_source: str) -> list:
    """Return SpecDisco `MethodContractUpdate`s for the method contracts that
    `new_source` changes; raise ContractChangeError if the change is not allowed.

    Allowed: changing method requires/ensures, method bodies (including loop
    invariants, asserts, ghost code), lemmas, and adding new declarations
    (helper functions, predicates, lemmas). Not allowed: adding/removing/renaming
    methods, changing method signatures, or changing an existing function,
    predicate or datatype -- the G2 check evaluates the old contracts in the
    candidate program, so redefining a helper could silently weaken them.
    Safe because the candidate must still verify against contracts that the
    G2 check proves are at least as strong as the old ones.
    """
    from specdisco.dafny_parser import parse_dafny
    from specdisco.strengthen import MethodContractUpdate

    old_decls, new_decls = parse_dafny(old_source), parse_dafny(new_source)

    def methods_by_name(decls) -> dict[str, Any]:
        ms = [d for d in decls if d.kind == "method"]
        dups = [n for n, k in Counter(d.name for d in ms).items() if k > 1]
        if dups:
            # SpecDisco's G2 check indexes methods by simple name.
            raise ContractChangeError(f"ambiguous method names: {sorted(dups)}")
        return {d.name: d for d in ms}

    old_m, new_m = methods_by_name(old_decls), methods_by_name(new_decls)
    if set(old_m) != set(new_m):
        added, removed = sorted(set(new_m) - set(old_m)), sorted(set(old_m) - set(new_m))
        raise ContractChangeError(f"candidate adds or removes methods (added {added}, removed {removed})")
    changed_sigs = sorted(n for n in old_m if _signature(old_m[n]) != _signature(new_m[n]))
    if changed_sigs:
        raise ContractChangeError(f"candidate changes method signatures: {changed_sigs}")

    def frozen(decls, src) -> dict[tuple, str]:
        return {
            (d.kind, d.qualified_name): _normalize(src[d.span.start:d.span.end])
            for d in decls if d.kind in _FROZEN_KINDS
        }

    old_f, new_f = frozen(old_decls, old_source), frozen(new_decls, new_source)
    touched = sorted(q for (k, q), text in old_f.items() if new_f.get((k, q)) != text)
    if touched:
        raise ContractChangeError(f"candidate changes or removes existing functions/predicates/datatypes: {touched}")

    def exprs(clauses) -> list[str]:
        return [re.sub(r"\s+", " ", c.expr).strip() for c in clauses]

    updates = []
    for name, od in old_m.items():
        nd = new_m[name]
        old_req, new_req = exprs(od.requires), exprs(nd.requires)
        old_ens, new_ens = exprs(od.ensures), exprs(nd.ensures)
        if old_req != new_req or old_ens != new_ens:
            updates.append(MethodContractUpdate(
                method_name=name,
                new_requires=new_req if old_req != new_req else None,
                new_ensures=new_ens if old_ens != new_ens else None,
            ))
    if not updates:
        raise ContractChangeError("candidate does not change any method contract")
    return updates


def weak_methods(methods: list) -> list:
    """Methods SpecDisco flags as vacuous, unconstrained, or non-unique."""
    return [
        m for m in methods
        if m.vacuity == "vacuous" or m.unconstrained_return or m.uniqueness == "non_unique"
    ]


def format_weakness_notes(methods: list, source: str) -> str:
    """Human-readable description of each weak method, for the strengthen prompt."""
    from specdisco.dafny_parser import parse_dafny

    returns_by_qname = {
        d.qualified_name: [r.name for r in d.returns]
        for d in parse_dafny(source) if d.kind == "method"
    }
    lines = []
    for m in weak_methods(methods):
        q = m.qualified_name
        if m.vacuity == "vacuous":
            lines.append(
                f"- method `{q}`: its preconditions are unsatisfiable (no input satisfies the"
                " `requires`), so its contract is vacuous."
            )
            continue
        if m.unconstrained_return:
            rets = ", ".join(f"`{r}`" for r in returns_by_qname.get(q, [])) or "its return values"
            lines.append(f"- method `{q}`: {rets} not mentioned in any `ensures` clause.")
        if m.uniqueness == "non_unique":
            lines.append(
                f"- method `{q}`: two calls with the same inputs may return different results"
                " according to its `ensures` clauses, so the contract does not determine the output."
            )
    return "\n".join(lines)


def spec_summary(methods: list) -> dict[str, Any]:
    """Compact per-program summary stored on agenda objects."""
    return {
        "eligible_methods": len(methods),
        "unique_methods": sum(1 for m in methods if m.uniqueness == "unique"),
        "non_unique_methods": sum(1 for m in methods if m.uniqueness == "non_unique"),
        "vacuous_methods": sum(1 for m in methods if m.vacuity == "vacuous"),
        "unconstrained_methods": sum(1 for m in methods if m.unconstrained_return),
        "weak_methods": [m.qualified_name for m in weak_methods(methods)],
    }


def is_improvement(old_methods: list, new_methods: list) -> tuple[bool, str]:
    """Accept only if output-unique methods strictly increase, no method loses
    uniqueness, and vacuous/unconstrained counts do not increase."""
    old = {m.qualified_name: m for m in old_methods}
    new = {m.qualified_name: m for m in new_methods}
    lost = [q for q, m in old.items() if m.uniqueness == "unique" and (q not in new or new[q].uniqueness != "unique")]
    if lost:
        return False, f"methods lost output uniqueness: {sorted(lost)}"
    so, sn = spec_summary(old_methods), spec_summary(new_methods)
    if sn["vacuous_methods"] > so["vacuous_methods"]:
        return False, "more vacuous methods"
    if sn["unconstrained_methods"] > so["unconstrained_methods"]:
        return False, "more unconstrained methods"
    if sn["unique_methods"] <= so["unique_methods"]:
        return False, f"output-unique methods did not increase ({so['unique_methods']} -> {sn['unique_methods']})"
    return True, f"output-unique methods {so['unique_methods']} -> {sn['unique_methods']}"


def _proof_only_failure(ver: Any) -> bool:
    """True if the program parses and resolves and only its proofs fail, so the fixer
    can take it over. The backend labels only postcondition failures GOAL_UNPROVEN;
    other proof failures (assertions, invariants, index bounds, ...) come back as FAIL.
    Dafny prints its "verifier finished" summary only after parsing and resolution succeed."""
    if ver.outcome == VerificationOutcome.GOAL_UNPROVEN:
        return True
    out = (ver.stdout or "") + "\n" + (ver.stderr or "")
    return ver.outcome == VerificationOutcome.FAIL and "Dafny program verifier finished with" in out


def _first_error(stdout: str, stderr: str, limit: int = 300) -> str:
    """First error line from verifier output, for retry feedback."""
    for line in (stdout + "\n" + stderr).splitlines():
        if "Error" in line or "error" in line:
            return line.strip()[:limit]
    return ""


class SpecStrengthener(Worker):
    """Consumes 'strengthen' tasks: tightens weak contracts of verified Dafny programs."""

    def __init__(
        self,
        llm: Any,
        language: str = 'dafny',
        max_attempts: int = 2,
        attempt_priority_factor: float = 0.9,
        interest_success_boost: float = 1.2,
        interest_recursion_gamma: float = 0.0,
        distill: Optional[Literal['success-only', 'all']] = 'success-only',
        spec_time_limit: int = 8,
        max_program_tokens: Optional[int] = DEFAULT_MAX_PROGRAM_TOKENS,
        interest_handoff: float = 2.0,
        handoff_task_type: str = "repair",
        log_diff_chars: int = 4000,
    ) -> None:
        if language.lower() != 'dafny':
            raise ValueError(f"SpecStrengthener supports language='dafny' only, got {language!r}")
        ensure_specdisco_importable()
        from specdisco.filter import diagnose_methods_fast
        from specdisco.strengthen import check_g2_monotonic
        self._diagnose = diagnose_methods_fast
        self._check_g2 = check_g2_monotonic

        self._llm = llm
        self._language = language.lower()
        self._backend = Language[language.upper()].get_backend()
        self._max_attempts = max_attempts
        self._attempt_priority_factor = float(attempt_priority_factor)
        self._interest_success_boost = float(interest_success_boost)
        self._interest_recursion_gamma = float(interest_recursion_gamma)
        self._distill = distill
        self._spec_time_limit = spec_time_limit
        self._max_program_tokens = max_program_tokens
        # Interest of a candidate handed to the fixer. The Initiator gives its own
        # GOAL_UNPROVEN programs 1.5; at the default 1.0 these repairs starve.
        self._interest_handoff = float(interest_handoff)
        # Task type for handed-off candidates; a dedicated LLMFixer with a matching
        # task_type keeps them from starving behind the main repair queue.
        self._handoff_task_type = handoff_task_type
        self._log_diff_chars = int(log_diff_chars)
        self._chain = self._llm | CodeOutputParser()

    async def _record_distill(self, agenda: Agenda, parent: str, program: str, notes: str,
                              diff_text: str, outcome: str) -> None:
        if self._distill == 'all' or (self._distill == 'success-only' and outcome == 'success'):
            distill_obj = {
                "prompt": "strengthen",
                "arguments": {"program": program, "notes": notes},
                "response": diff_text,
                "outcome": outcome,
            }
            await agenda.create_object(Object(
                path="distil/example.json",
                type="distill-example",
                parents=[parent],
                content=json.dumps(distill_obj, ensure_ascii=False).encode("utf-8"),
            ))

    async def _reject(self, agenda: Agenda, task: Task, status: Any, reason: str) -> None:
        failures = list(status.worker_notes.get('strengthen_failures', [])) + [reason]
        logger.info("Strengthen task %s rejected: %s", task.id, reason)
        if len(failures) >= self._max_attempts:
            await agenda.update_task(task.id, work_status=WorkStatus.FAILED,
                                     new_notes={"strengthen_failures": failures})
        else:
            await agenda.update_task(task.id, work_status=WorkStatus.ATTEMPTED,
                                     priority_factor=self._attempt_priority_factor,
                                     new_notes={"strengthen_failures": failures})

    async def _hand_to_fixer(self, agenda: Agenda, task: Task, program_path: str, snapshot_path: str,
                             snap_obj: Any, src: str, notes: str, diff_text: str, new_text: str,
                             ver: Any, why: str, old_summary: dict, new_summary: dict) -> None:
        logger.info("Strengthen task %s handed to fixer for %s: %s", task.id, program_path, why)
        await self._record_distill(agenda, snapshot_path, src, notes, diff_text, "goal_unproven")
        snap_props = getattr(snap_obj, 'properties', {}) or {}
        stem, ext = os.path.splitext(os.path.basename(program_path))
        cand_path = await agenda.create_object(Object(
            path=f"programs/{stem}-str{ext}",
            type=f"{self._language}-program",
            parents=[snapshot_path],
            content=new_text.encode("utf-8"),
            interestingness=self._interest_handoff,
            properties={
                "parent_idea": snap_props.get("parent_idea"),
                "strengthen_candidate_of": snapshot_path,
                "specdisco": new_summary,
                "verification_outcome": ver.outcome.name,
                "verification_stdout": ver.stdout,
                "verification_stderr": ver.stderr,
            },
        ))
        if program_within_limit(new_text, self._max_program_tokens):
            await agenda.add_task(Task(
                id="rep", type=self._handoff_task_type,
                properties={"program": cand_path},
                interest_dependencies=[cand_path],
            ))
        await agenda.update_task(task.id, work_status=WorkStatus.DONE, new_notes={
            "spec": "handed_to_fixer",
            "candidate": cand_path,
            "specdisco_before": old_summary,
            "specdisco_after": new_summary,
        })

    async def work(self, agenda: Agenda, fuel: int) -> None:
        while fuel > 0:
            result = await agenda.claim_next_tasks(type="strengthen")
            if result is None:
                break

            task, status = result[0]
            fuel -= 1

            try:
                program_path = task.properties.get("program")
                snapshot_path = task.properties.get("snapshot")
                assert program_path and snapshot_path

                snap_obj = await agenda.get_object(snapshot_path)
                assert snap_obj and snap_obj.content
                src = snap_obj.content.decode("utf-8")

                old_methods = self._diagnose(src, time_limit=self._spec_time_limit)
                old_summary = spec_summary(old_methods)
                await agenda.update_object(snapshot_path, new_properties={"specdisco": old_summary})

                if not weak_methods(old_methods):
                    await agenda.update_task(task.id, work_status=WorkStatus.DONE,
                                             new_notes={"spec": "strong", "specdisco": old_summary})
                    continue

                notes = format_weakness_notes(old_methods, src)
                previous = list(status.worker_notes.get('strengthen_failures', []))
                if previous:
                    notes += "\n\nPrevious attempts on this program were rejected:\n" + "\n".join(
                        f"- {r}" for r in previous)
                msgs = _to_langchain_messages(
                    self._backend.prompt_builder.strengthen(
                        program=src,
                        notes=notes,
                        example_before=TEXT_BEFORE_EXAMPLE,
                        example_diff=TEXT_DIFF_EXAMPLE,
                        example_after=TEXT_AFTER_EXAMPLE,
                    )
                )
                diff_text = self._chain.invoke(msgs).strip()

                async def reject(outcome: str, reason: str) -> None:
                    # Log the rejected diff so rejections can be diagnosed from worker logs.
                    logger.info("Strengthen task %s rejected diff (%s):\n%s", task.id, outcome,
                                diff_text[:self._log_diff_chars])
                    await self._record_distill(agenda, snapshot_path, src, notes, diff_text, outcome)
                    await self._reject(agenda, task, status, reason)

                try:
                    new_text = apply_text_diff(src, diff_text)
                except Exception as e:
                    await reject("diff_error", f"diff_error: {e}")
                    continue

                try:
                    updates = contract_updates(src, new_text)
                except ContractChangeError as e:
                    await reject("disallowed_change", f"disallowed_change: {e}")
                    continue

                new_prog = Program(new_text, Language[self._language.upper()], name=program_path)
                ver = self._backend.verify(new_prog)
                if ver.outcome != VerificationOutcome.SUCCESS and not _proof_only_failure(ver):
                    await reject(ver.outcome.name.lower(), f"verification: {ver.outcome.name}: "
                                 f"{_first_error(ver.stdout, ver.stderr)}")
                    continue

                # The spec checks only verify their own injected lemmas, so they
                # are meaningful even when the candidate's bodies do not verify yet.
                g2 = self._check_g2(src, new_text, updates, time_limit=self._spec_time_limit)
                if not g2.passed:
                    g2_status = (getattr(g2, "details", None) or {}).get("status")
                    await reject("g2_fail", f"g2: {g2.reason} [dafny status: {g2_status}]")
                    continue

                new_methods = self._diagnose(new_text, time_limit=self._spec_time_limit)
                ok, why = is_improvement(old_methods, new_methods)
                if not ok:
                    await reject("no_improvement", f"no_improvement: {why}")
                    continue
                new_summary = spec_summary(new_methods)

                if ver.outcome != VerificationOutcome.SUCCESS:
                    # The contracts are a proven strengthening but the proof does not go
                    # through yet: hand the candidate to the fixer as a normal repair task.
                    await self._hand_to_fixer(agenda, task, program_path, snapshot_path, snap_obj,
                                              src, notes, diff_text, new_text, ver,
                                              why, old_summary, new_summary)
                    continue

                # Accepted.
                logger.info("Strengthen task %s accepted for %s: %s", task.id, program_path, why)
                await self._record_distill(agenda, snapshot_path, src, notes, diff_text, "success")

                snap_props = getattr(snap_obj, 'properties', {}) or {}
                await agenda.create_object(Object(
                    path=f"dataset/{os.path.basename(program_path)}",
                    type=f"{self._language}-program",
                    parents=[program_path],
                    content=new_text.encode("utf-8"),
                    properties={
                        "verification_status": "success",
                        "parent_idea": snap_props.get("parent_idea"),
                        "strengthened_from": snapshot_path,
                        "specdisco": new_summary,
                    },
                ))

                # Update the live program only if no other worker has changed it since
                # the snapshot; its pending 'extend' task then extends the stronger version.
                current = await agenda.get_object(program_path)
                in_place = bool(current and current.content == snap_obj.content)
                if in_place:
                    await agenda.update_object(
                        program_path,
                        new_content=new_text.encode("utf-8"),
                        interest_factor=self._interest_success_boost,
                        interest_recursion_gamma=self._interest_recursion_gamma,
                        new_properties={
                            "verification_outcome": ver.outcome.name,
                            "verification_stdout": ver.stdout,
                            "verification_stderr": ver.stderr,
                        },
                    )

                await agenda.update_task(task.id, work_status=WorkStatus.DONE, new_notes={
                    "spec": "strengthened",
                    "in_place": in_place,
                    "specdisco_before": old_summary,
                    "specdisco_after": new_summary,
                })

            except Exception as e:
                logger.exception("Error processing strengthen task %s: %s", task.id, e)
                await agenda.update_task(task.id, work_status=WorkStatus.FAILED, new_notes={"error": str(e)})
