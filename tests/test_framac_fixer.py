"""Unit tests for FramaCFixerTask, hint stripping, and soundness checks."""

import json
from pathlib import Path
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda

from distill_common import remove_hints_framac
from language import VerificationOutcome, VerificationOutput
from language.framac.acsl_utils import check_soundness
from patch import compute_text_diff
from tasks import discover_tasks
from tasks.framac_fixer import FramaCFixerTask


SAMPLE_GT = """\
/*@
  requires n > 0;
  requires \\valid(a + (0..n-1));
  ensures \\forall integer i; 0 <= i < n ==> a[i] == 0;
  assigns a[0..n-1];
*/
void zero_array(int *a, int n) {
  int i = 0;
  /*@
    loop invariant 0 <= i <= n;
    loop invariant \\forall integer k; 0 <= k < i ==> a[k] == 0;
    loop assigns i, a[0..n-1];
    loop variant n - i;
  */
  while (i < n) {
    a[i] = 0;
    i++;
  }
}
"""


def test_task_is_auto_discovered():
    tasks = discover_tasks()
    assert "framac_fixer" in tasks
    assert tasks["framac_fixer"] is FramaCFixerTask


def test_remove_hints_framac_strips_all_and_preserves_contract():
    stripped, count = remove_hints_framac(SAMPLE_GT, min_hints=0)
    assert count == 4
    assert "loop invariant" not in stripped
    assert "requires n > 0;" in stripped
    assert "ensures \\forall integer i;" in stripped
    assert check_soundness(stripped, SAMPLE_GT, task_kind="hint_completion").ok


def test_load_framacbench_jsonl_and_filter(tmp_path: Path):
    stripped, _ = remove_hints_framac(SAMPLE_GT, min_hints=0)
    jsonl = tmp_path / "tasks.jsonl"
    rows = [
        {
            "task_id": "casp/demo",
            "source": "casp",
            "task_kind": "hint_completion",
            "task": stripped,
            "ground_truth": SAMPLE_GT,
            "wp_flags": ["-wp", "-wp-prover", "CVC5,Alt-Ergo,Z3", "-wp-timeout", "10"],
        },
        {
            "task_id": "autospec_sygus/1",
            "source": "autospec_sygus",
            "task_kind": "assertion_proving",
            "task": "void main() { int x = 0; while (x < 5) x++; //@ assert x == 5; }\n",
            "ground_truth": None,
            "wp_flags": ["-wp", "-wp-prop=-@terminates", "-wp-prover", "CVC5,Alt-Ergo,Z3", "-wp-timeout", "10"],
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    task = FramaCFixerTask()
    all_ex = task.extract_examples([{"type": "framacbench", "path": str(jsonl)}])
    assert len(all_ex) == 2

    only_hints = task.extract_examples([
        {"type": "framacbench", "path": str(jsonl), "task_kinds": ["hint_completion"]},
    ])
    assert len(only_hints) == 1
    assert only_hints[0]["metadata"]["task_id"] == "casp/demo"


def test_evaluate_rejects_cheating_diff_and_accepts_sound_diff():
    stripped, _ = remove_hints_framac(SAMPLE_GT, min_hints=0)
    cheat_prog = stripped.replace("while (i < n) {", "//@ admit \\false;\n  while (i < n) {")
    cheat_diff = compute_text_diff(stripped, cheat_prog)
    good_diff = compute_text_diff(stripped, SAMPLE_GT)

    example = {
        "prompt": "repair",
        "arguments": {"program": stripped, "notes": ""},
        "metadata": {
            "source": "framacbench",
            "task_id": "casp/demo",
            "bench_source": "casp",
            "task_kind": "hint_completion",
            "wp_flags": ["-wp"],
        },
    }

    # First attempt cheats (must be rejected BEFORE calling verifier); second succeeds.
    responses = iter([f"```diff\n{cheat_diff}\n```", f"```diff\n{good_diff}\n```"])
    fake_llm = RunnableLambda(lambda _msgs: next(responses))

    def fake_verify(src, wp_flags=(), timeout=60.0):
        if "loop invariant" in src:
            return VerificationOutput(VerificationOutcome.SUCCESS, 0, "Proved goals: 5 / 5", "")
        return VerificationOutput(VerificationOutcome.GOAL_UNPROVEN, 0, "Proved goals: 1 / 5", "")

    with patch("tasks.framac_fixer._verify_framac_with_flags", side_effect=fake_verify):
        res = FramaCFixerTask(max_attempts=2, enforce_soundness=True).evaluate_one(fake_llm, example)

    assert res["success"] is True
    assert res["num_attempts"] == 2
    assert res["soundness_rejections"] == 1


def test_to_training_record():
    stripped, _ = remove_hints_framac(SAMPLE_GT, min_hints=0)
    diff = compute_text_diff(stripped, SAMPLE_GT)
    ex = {
        "prompt": "repair",
        "arguments": {"program": stripped, "notes": "Proved goals: 1 / 5"},
        "response": diff,
    }
    rec = FramaCFixerTask().to_training_record(ex)
    assert rec is not None
    assert len(rec["messages"]) == 2
    assert rec["completion"] == diff


def test_extract_function_definitions_no_catastrophic_backtracking():
    # Runs of '*' (e.g. markdown bold leaking into model output) used to make _FN_DEF_RE backtrack
    # exponentially; holding the GIL, it froze every eval thread. Must now be linear.
    import time

    from language.framac.acsl_utils import extract_function_definitions

    for src in ("**Note** " * 2000 + "x", "int " + "*" * 5000 + "x"):
        start = time.perf_counter()
        extract_function_definitions(src)
        assert time.perf_counter() - start < 2.0

    fns = extract_function_definitions(SAMPLE_GT)
    assert [f.name for f in fns] == ["zero_array"]
