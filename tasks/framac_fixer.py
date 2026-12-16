#!/usr/bin/env python3
"""
Frama-C fixer task: annotate/repair Frama-C (C + ACSL) programs via iterative
LLM-guided diff application, with soundness guarding against spec hacking.

Supports data sources:
  - framacbench: load tasks from formal-disco-frama-c-bench `data/tasks.jsonl`
  - pickle: load repair examples or extract from verified framac-disco agendas
  - c: load `.c` files matching a glob pattern that fail verification

Parallel to tasks/verus_fixer.py and tasks/fixer.py, using the Frama-C WP backend.
"""

from __future__ import annotations

import glob as globmod
import json
import logging
import os
import re
import shlex
import subprocess
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from tqdm import tqdm

from code_output_parser import CodeOutputParser
from distill_common import get_content, load_verified_programs, remove_hints_framac
from language import Language, VerificationOutcome, VerificationOutput
from language.framac.acsl_utils import check_soundness
from patch import (
    TEXT_AFTER_EXAMPLE,
    TEXT_BEFORE_EXAMPLE,
    TEXT_DIFF_EXAMPLE,
    apply_text_diff,
    compute_text_diff,
)
from tasks import EvaluationTask, _to_langchain_messages, load_pickle_source

_backend = Language.FRAMAC.get_backend()
_PROVED_RE = re.compile(r"Proved goals:\s*(\d+)\s*/\s*(\d+)")
_DEFAULT_WP_FLAGS = ("-wp", "-wp-prover", "CVC5,Alt-Ergo,Z3", "-wp-timeout", "10")

logger = logging.getLogger(__name__)


def _verify_framac_with_flags(
    source: str,
    wp_flags: Sequence[str] = _DEFAULT_WP_FLAGS,
    timeout: float = 60.0,
) -> VerificationOutput:
    """Invoke Frama-C WP with explicit task flags (requiring >= 1 goal and all proved)."""
    env_cmd = os.environ.get("FRAMAC_CMD")
    if env_cmd:
        cmd_prefix = shlex.split(env_cmd)
    else:
        cmd_prefix = [os.environ.get("FRAMAC_BINARY", "frama-c")]

    flags = list(wp_flags)
    if "-wp-cache" not in flags:
        flags.extend(["-wp-cache", "none"])

    with tempfile.NamedTemporaryFile(mode="w", suffix=".c", encoding="utf-8", delete=False) as tmp:
        tmp.write(source)
        tmp_path = Path(tmp.name)

    try:
        proc = subprocess.run(
            [*cmd_prefix, *flags, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode("utf-8", errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode("utf-8", errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return VerificationOutput(
            outcome=VerificationOutcome.GOAL_UNPROVEN,
            status=-1,
            stdout=out,
            stderr=err + "\nTimeoutExpired",
        )
    except Exception as e:
        return VerificationOutput(
            outcome=VerificationOutcome.FAIL,
            status=-1,
            stdout="",
            stderr=str(e),
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        return VerificationOutput(
            outcome=VerificationOutcome.FAIL,
            status=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
        )

    m = _PROVED_RE.search(combined)
    if m:
        proved, total = int(m.group(1)), int(m.group(2))
        if total > 0 and proved == total:
            outcome = VerificationOutcome.SUCCESS
        else:
            outcome = VerificationOutcome.GOAL_UNPROVEN
    else:
        outcome = VerificationOutcome.FAIL

    return VerificationOutput(
        outcome=outcome,
        status=proc.returncode,
        stdout=proc.stdout or "",
        stderr=proc.stderr or "",
    )


class FramaCFixerTask(EvaluationTask):
    """Annotate/repair Frama-C (C + ACSL) programs by generating and applying diffs."""

    name = "framac_fixer"
    prompt_type = "repair"

    def __init__(
        self,
        max_attempts: int = 3,
        enforce_soundness: bool = True,
        verify_timeout: float = 60.0,
        verbose: bool = False,
    ):
        self.max_attempts = max_attempts
        self.enforce_soundness = enforce_soundness
        self.verify_timeout = verify_timeout
        self.verbose = verbose
        self._chain = None

    def _ensure_chain(self, llm: Any) -> None:
        if self._chain is not None:
            return
        self._chain = llm | CodeOutputParser()

    # ------------------------------------------------------------------
    # (a) Data extraction
    # ------------------------------------------------------------------

    def extract_examples(self, sources: list[dict]) -> list[dict]:
        examples: list[dict] = []

        for source in sources:
            src_type = source.get("type", "pickle")

            if src_type == "pickle":
                if source.get("prompt_types"):
                    examples.extend(load_pickle_source(source))
                elif source.get("extract_from_verified", False):
                    examples.extend(self._extract_from_verified(source))
                else:
                    examples.extend(load_pickle_source({**source, "prompt_types": ["repair"]}))

            elif src_type == "framacbench":
                examples.extend(self._load_framacbench(source))

            elif src_type == "c":
                examples.extend(self._load_c_files(source))

        return examples

    def extract_one(
        self,
        path: str,
        obj: Any,
        min_hints: int = 1,
        verify_stripped: bool = True,
        partial: bool = True,
        wp_flags: Sequence[str] = _DEFAULT_WP_FLAGS,
    ) -> tuple[list[dict], Counter]:
        """Extract repair examples from a single verified Frama-C program by stripping hints."""
        examples: list[dict] = []
        stats: Counter = Counter()

        program_content = get_content(obj)
        if not program_content:
            stats["skip_no_content"] += 1
            return examples, stats

        original_program, trivial_diff = True, False

        while True:
            strip_min = 1 if partial else 0
            stripped_program, num_hints = remove_hints_framac(
                program_content, min_hints=strip_min, strip_asserts=True,
            )

            if num_hints < min_hints:
                if original_program:
                    stats["skip_too_few_hints"] += 1
                break

            if verify_stripped:
                ver = _verify_framac_with_flags(
                    stripped_program, wp_flags=wp_flags, timeout=self.verify_timeout,
                )
                trivial_diff = ver.outcome == VerificationOutcome.SUCCESS
                notes = f"Frama-C WP output:\nstdout:\n{ver.stdout}\n\nstderr:\n{ver.stderr}"
            else:
                notes = "(verification not run)"

            if not trivial_diff:
                if stripped_program == program_content:
                    stats["skip_no_change"] += 1
                    break
                diff = compute_text_diff(stripped_program, program_content)
                try:
                    roundtrip_ok = apply_text_diff(stripped_program, diff) == program_content
                except Exception:
                    roundtrip_ok = False
                if not roundtrip_ok:
                    stats["skip_diff_roundtrip_fail"] += 1
                else:
                    ver_status = obj.properties.get("verification_status", "success")
                    examples.append({
                        "prompt": "repair",
                        "arguments": {"program": stripped_program, "notes": notes},
                        "response": diff,
                        "outcome": ver_status,
                        "language": "Frama-C",
                        "metadata": {
                            "source": "framac_fixer_distill",
                            "program_path": path,
                            "hints_removed": num_hints,
                            "task_kind": "hint_completion",
                            "wp_flags": list(wp_flags),
                        },
                    })
                    stats["examples_created"] += 1

            program_content = stripped_program
            original_program = False
            if not partial:
                break

        return examples, stats

    def _extract_from_verified(self, source: dict) -> list[dict]:
        """Generate repair examples by stripping hints from verified framac-disco agendas."""
        n_threads = source.get("workers", 16)
        pickle_path = Path(source["path"])
        min_hints = source.get("min_hints", 1)
        verify_stripped = source.get("verify_stripped", True)
        partial = source.get("partial", True)
        wp_flags = tuple(source.get("wp_flags", _DEFAULT_WP_FLAGS))

        verified = load_verified_programs(
            pickle_path,
            source.get("include_goal_unproven", False),
            language="framac",
        )

        all_examples: list[dict] = []
        total_stats: Counter = Counter()

        with ThreadPoolExecutor(max_workers=n_threads) as executor:
            futures = {
                executor.submit(
                    self.extract_one, path, obj, min_hints, verify_stripped, partial, wp_flags,
                ): path
                for path, obj in verified
            }
            with tqdm(total=len(futures), desc="Generating framac_fixer examples") as pbar:
                for future in as_completed(futures):
                    examples, stats = future.result()
                    all_examples.extend(examples)
                    total_stats.update(stats)
                    pbar.update(1)

        logger.info(f"Frama-C fixer extraction stats: {dict(total_stats)}")
        return all_examples

    def _load_framacbench(self, source: dict) -> list[dict]:
        """Load tasks from formal-disco-frama-c-bench `data/tasks.jsonl`."""
        jsonl_path = Path(source.get("path", source.get("jsonl_path", "")))
        if not jsonl_path.exists():
            logger.warning(f"Frama-C Bench file not found: {jsonl_path}")
            return []

        allowed_sources = set(source["sources"]) if source.get("sources") else None
        allowed_kinds = set(source["task_kinds"]) if source.get("task_kinds") else None
        preverify = source.get("preverify", False)

        tasks: list[dict] = []
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if allowed_sources and rec.get("source") not in allowed_sources:
                        continue
                    if allowed_kinds and rec.get("task_kind") not in allowed_kinds:
                        continue
                    tasks.append(rec)

        examples: list[dict] = []
        for task in tasks:
            prog_text = task.get("task", "")
            if not prog_text:
                continue
            wp_flags = list(task.get("wp_flags") or _DEFAULT_WP_FLAGS)

            if preverify:
                ver = _verify_framac_with_flags(prog_text, wp_flags=wp_flags, timeout=self.verify_timeout)
                notes = f"Frama-C WP output:\nstdout:\n{ver.stdout}\n\nstderr:\n{ver.stderr}"
            else:
                notes = ""

            example: dict[str, Any] = {
                "prompt": "repair",
                "arguments": {"program": prog_text, "notes": notes},
                "metadata": {
                    "source": "framacbench",
                    "task_id": task.get("task_id", ""),
                    "bench_source": task.get("source", ""),
                    "task_kind": task.get("task_kind", "hint_completion"),
                    "wp_flags": wp_flags,
                },
            }
            if task.get("ground_truth"):
                example["ground_truth"] = task["ground_truth"]
            examples.append(example)

        logger.info(f"Loaded {len(examples)} tasks from Frama-C Bench: {jsonl_path}")
        return examples

    def _load_c_files(self, source: dict) -> list[dict]:
        """Load `.c` files matching a glob pattern, keeping those that fail verification."""
        pattern = source["glob"]
        wp_flags = list(source.get("wp_flags", _DEFAULT_WP_FLAGS))
        task_kind = source.get("task_kind", "hint_completion")
        files = sorted(globmod.glob(pattern, recursive=True))

        examples: list[dict] = []
        for filepath in tqdm(files, desc="Verifying .c files"):
            try:
                text = Path(filepath).read_text(encoding="utf-8")
            except Exception as e:
                logger.warning(f"Failed to read {filepath}: {e}")
                continue

            ver = _verify_framac_with_flags(text, wp_flags=wp_flags, timeout=self.verify_timeout)
            if ver.outcome == VerificationOutcome.SUCCESS:
                continue

            notes = f"Frama-C WP output:\nstdout:\n{ver.stdout}\n\nstderr:\n{ver.stderr}"
            examples.append({
                "prompt": "repair",
                "arguments": {"program": text, "notes": notes},
                "metadata": {
                    "source": "c",
                    "file_path": filepath,
                    "task_kind": task_kind,
                    "wp_flags": wp_flags,
                },
            })

        logger.info(f"Loaded {len(examples)} failing .c files from {pattern}")
        return examples

    # ------------------------------------------------------------------
    # (b) Evaluation
    # ------------------------------------------------------------------

    def evaluate_one(self, llm: Any, example: dict) -> dict:
        self._ensure_chain(llm)

        args = example.get("arguments", example)
        meta = example.get("metadata", {})
        program = args.get("program", "")
        name = meta.get("task_id") or meta.get("file_path") or meta.get("program_path", "program")
        task_kind = meta.get("task_kind", "hint_completion")
        wp_flags = tuple(meta.get("wp_flags") or _DEFAULT_WP_FLAGS)
        bench_source = meta.get("bench_source", meta.get("source", ""))

        return self._fix(
            llm,
            program,
            name,
            task_kind=task_kind,
            wp_flags=wp_flags,
            bench_source=bench_source,
        )

    def _fix(
        self,
        llm: Any,
        prog_text: str,
        program_name: str,
        *,
        task_kind: str = "hint_completion",
        wp_flags: Sequence[str] = _DEFAULT_WP_FLAGS,
        bench_source: str = "",
    ) -> dict:
        """Pass@k independent diff generation + soundness guard + Frama-C WP verification."""
        current_text = prog_text
        interaction_log: list[dict] = []
        soundness_rejections = 0

        ver = _verify_framac_with_flags(current_text, wp_flags=wp_flags, timeout=self.verify_timeout)
        if ver.outcome == VerificationOutcome.SUCCESS:
            return {
                "success": True,
                "program_name": program_name,
                "bench_source": bench_source,
                "task_kind": task_kind,
                "num_attempts": 0,
                "verification_outcome": "SUCCESS",
                "soundness_rejections": 0,
                "final_program": current_text,
            }
        ver_notes = f"Frama-C WP output:\nstdout:\n{ver.stdout}\n\nstderr:\n{ver.stderr}"

        for attempt in range(self.max_attempts):
            if self.verbose:
                logger.info(f"Attempt {attempt + 1}/{self.max_attempts} for {program_name}")

            msgs = _to_langchain_messages(_backend.prompt_builder.repair(
                program=current_text,
                notes=ver_notes,
                example_before=TEXT_BEFORE_EXAMPLE,
                example_diff=TEXT_DIFF_EXAMPLE,
                example_after=TEXT_AFTER_EXAMPLE,
            ))

            try:
                diff_text = self._chain.invoke(msgs).strip()
            except Exception as e:
                logger.warning(f"LLM call failed for {program_name}: {e}")
                interaction_log.append({"program": current_text, "notes": ver_notes, "result": f"Error: {e}"})
                continue

            interaction: dict[str, Any] = {"program": current_text, "notes": ver_notes, "diff": diff_text}

            try:
                repaired_text = apply_text_diff(current_text, diff_text)
            except Exception as e:
                logger.warning(f"Failed to apply diff for {program_name}: {e}")
                interaction_log.append({**interaction, "result": f"Error: {e}"})
                continue

            if self.enforce_soundness:
                sound = check_soundness(current_text, repaired_text, task_kind=task_kind)
                if not sound.ok:
                    soundness_rejections += 1
                    interaction_log.append({
                        **interaction,
                        "result": repaired_text,
                        "soundness_ok": False,
                        "soundness_reasons": list(sound.reasons),
                    })
                    continue

            ver = _verify_framac_with_flags(repaired_text, wp_flags=wp_flags, timeout=self.verify_timeout)
            result_notes = f"Frama-C WP output:\nstdout:\n{ver.stdout}\n\nstderr:\n{ver.stderr}"
            interaction_log.append({
                **interaction,
                "result": repaired_text,
                "soundness_ok": True,
                "result_notes": result_notes,
            })

            if ver.outcome == VerificationOutcome.SUCCESS:
                return {
                    "success": True,
                    "program_name": program_name,
                    "bench_source": bench_source,
                    "task_kind": task_kind,
                    "num_attempts": attempt + 1,
                    "verification_outcome": "SUCCESS",
                    "soundness_rejections": soundness_rejections,
                    "final_program": repaired_text,
                    "interaction_log": interaction_log,
                }

        return {
            "success": False,
            "program_name": program_name,
            "bench_source": bench_source,
            "task_kind": task_kind,
            "num_attempts": self.max_attempts,
            "verification_outcome": ver.outcome.name if ver else "UNKNOWN",
            "soundness_rejections": soundness_rejections,
            "final_program": current_text,
            "interaction_log": interaction_log,
        }

    # ------------------------------------------------------------------
    # (c) Training records
    # ------------------------------------------------------------------

    def to_training_record(self, example: dict) -> dict | None:
        response = example.get("response")
        if not response:
            return None

        args = example.get("arguments", {})
        messages = _backend.prompt_builder.repair(
            program=args.get("program", ""),
            notes=args.get("notes", ""),
            example_before=TEXT_BEFORE_EXAMPLE,
            example_diff=TEXT_DIFF_EXAMPLE,
            example_after=TEXT_AFTER_EXAMPLE,
        )
        return {"messages": messages, "completion": str(response)}
