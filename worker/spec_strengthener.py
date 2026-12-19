"""Worker that strengthens weak specifications of verified Dafny programs.

When a program verifies, the initiator/fixer/extender (with `spec_strengthen`
enabled) enqueue a 'strengthen' task pointing at the immutable `dataset/`
snapshot of the verified program. This worker:

  1. Scores the snapshot with SpecDisco (batched non-vacuity + output
     uniqueness, two Dafny calls). Programs with strong specs are marked done
     without any LLM call.
  2. Otherwise, describes the weak methods to the LLM and asks for a diff that
     changes only method `requires`/`ensures`.
  3. Accepts the candidate only if: the change touches method contracts only;
     the program still verifies; SpecDisco's G2 check proves no precondition
     narrowing / postcondition retreat; and the number of output-unique methods
     strictly increases with no new vacuous or unconstrained methods.
  4. On acceptance, records a 'strengthen' distillation example and a new
     `dataset/` object. The live program object is updated in place only if it
     still holds the snapshot content (an extender may have moved it on).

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
    """The candidate changed something other than method requires/ensures."""


_CONTRACT_KINDS = ("requires", "ensures")


def _contract_skeleton(source: str) -> str:
    """The program with all method requires/ensures removed, comments dropped, whitespace collapsed."""
    from specdisco.dafny_parser import parse_dafny
    from language.dafny import _remove_comments

    spans = []
    for d in parse_dafny(source):
        if d.kind != "method":
            continue
        for c in list(d.requires) + list(d.ensures):
            spans.append((c.span.start, c.span.end))
    out = source
    for start, end in sorted(spans, reverse=True):
        out = out[:start] + out[end:]
    out = _remove_comments(out)
    return re.sub(r"\s+", " ", out).strip()


def contract_only_updates(old_source: str, new_source: str) -> list:
    """Return SpecDisco `MethodContractUpdate`s if `new_source` differs from
    `old_source` only in method requires/ensures; raise ContractChangeError otherwise."""
    from specdisco.dafny_parser import parse_dafny
    from specdisco.strengthen import MethodContractUpdate

    if _contract_skeleton(old_source) != _contract_skeleton(new_source):
        raise ContractChangeError("candidate changes code outside method requires/ensures")

    def methods_by_name(src: str) -> dict[str, Any]:
        ms = [d for d in parse_dafny(src) if d.kind == "method"]
        names = [d.name for d in ms]
        dups = [n for n, k in Counter(names).items() if k > 1]
        if dups:
            # SpecDisco's G2 check indexes methods by simple name.
            raise ContractChangeError(f"ambiguous method names: {sorted(dups)}")
        return {d.name: d for d in ms}

    old_m = methods_by_name(old_source)
    new_m = methods_by_name(new_source)
    if set(old_m) != set(new_m):
        raise ContractChangeError("candidate adds or removes methods")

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
                    await self._record_distill(agenda, snapshot_path, src, notes, diff_text, outcome)
                    await self._reject(agenda, task, status, reason)

                try:
                    new_text = apply_text_diff(src, diff_text)
                except Exception as e:
                    await reject("diff_error", f"diff_error: {e}")
                    continue

                try:
                    updates = contract_only_updates(src, new_text)
                except ContractChangeError as e:
                    await reject("non_contract_change", f"non_contract_change: {e}")
                    continue

                new_prog = Program(new_text, Language[self._language.upper()], name=program_path)
                ver = self._backend.verify(new_prog)
                if ver.outcome != VerificationOutcome.SUCCESS:
                    await reject(ver.outcome.name.lower(), f"verification: {ver.outcome.name}")
                    continue

                g2 = self._check_g2(src, new_text, updates, time_limit=self._spec_time_limit)
                if not g2.passed:
                    await reject("g2_fail", f"g2: {g2.reason}")
                    continue

                new_methods = self._diagnose(new_text, time_limit=self._spec_time_limit)
                ok, why = is_improvement(old_methods, new_methods)
                if not ok:
                    await reject("no_improvement", f"no_improvement: {why}")
                    continue

                # Accepted.
                new_summary = spec_summary(new_methods)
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
