import json
import pickle
from pathlib import Path

from distill import build_sft_records


class DummyObj:
    def __init__(self, content: bytes):
        self.content = content


def _ex(prompt: str, outcome: str) -> bytes:
    return json.dumps(
        {
            "prompt": prompt,
            "arguments": {"idea": "do x", "program": "p", "notes": "n", "repo": "r", "readme": "m"},
            "response": "y",
            "outcome": outcome,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def test_build_sft_records_success_only(tmp_path: Path):
    data = {
        "objects": {
            "distil/a.json": DummyObj(_ex("implement", "success")),
            "distil/b.json": DummyObj(_ex("implement", "fail")),
        }
    }
    pkl = tmp_path / "agenda.pkl"
    pkl.write_bytes(pickle.dumps(data))

    recs, counts = build_sft_records(pickle_paths=[pkl], success_only=True)
    assert len(recs) == 1
    assert "prompt" in recs[0] and "completion" in recs[0]


def test_build_sft_records_all_outcomes(tmp_path: Path):
    data = {
        "objects": {
            "distil/a.json": DummyObj(_ex("implement", "success")),
            "distil/b.json": DummyObj(_ex("implement", "fail")),
        }
    }
    pkl = tmp_path / "agenda.pkl"
    pkl.write_bytes(pickle.dumps(data))

    recs, counts = build_sft_records(pickle_paths=[pkl], success_only=False)
    assert len(recs) == 2


def test_build_sft_records_multiple_pickles(tmp_path: Path):
    data1 = {
        "objects": {
            "distil/a.json": DummyObj(_ex("implement", "success")),
        }
    }
    data2 = {
        "objects": {
            "distil/b.json": DummyObj(_ex("implement", "success")),
        }
    }

    pkl1 = tmp_path / "agenda1.pkl"
    pkl2 = tmp_path / "agenda2.pkl"
    pkl1.write_bytes(pickle.dumps(data1))
    pkl2.write_bytes(pickle.dumps(data2))

    recs, counts = build_sft_records(pickle_paths=[pkl1, pkl2], success_only=True)
    assert len(recs) == 2


def _ex_with_response(prompt: str, response: str, outcome: str = "success", extra_args: dict | None = None) -> bytes:
    args = {"idea": "do x", "program": "p", "notes": "n", "repo": "r", "readme": "m"}
    if extra_args:
        args.update(extra_args)
    return json.dumps(
        {
            "prompt": prompt,
            "arguments": args,
            "response": response,
            "outcome": outcome,
        },
        ensure_ascii=False,
    ).encode("utf-8")


def test_build_sft_records_specdisco_filter_togglable(tmp_path: Path):
    strong_prog = (
        "method Double(x: int) returns (y: int)\n"
        "  ensures y == 2 * x\n"
        "{ y := x + x; }\n"
    )
    weak_prog = (
        "method Weak(x: int) returns (y: int)\n"
        "  requires x > 0\n"
        "  ensures y > x\n"
        "{ y := 2 * x; }\n"
    )
    vacuous_prog = (
        "method Vac(x: int) returns (y: int)\n"
        "  requires x > 0 && x < 0\n"
        "  ensures y == 0\n"
        "{ y := 0; }\n"
    )
    fn_only_prog = "function Inc(x: int): int { x + 1 }\n"

    data = {
        "objects": {
            "distil/strong.json": DummyObj(_ex_with_response("implement", strong_prog)),
            "distil/weak.json": DummyObj(_ex_with_response("implement", weak_prog)),
            "distil/vacuous.json": DummyObj(_ex_with_response("implement", vacuous_prog)),
            "distil/fn_only.json": DummyObj(_ex_with_response("implement", fn_only_prog)),
        }
    }
    pkl = tmp_path / "agenda.pkl"
    pkl.write_bytes(pickle.dumps(data))

    # Default (spec_filter_enabled=False): keeps all 4 verified examples
    recs_off, counts_off = build_sft_records(
        pickle_paths=[pkl], success_only=True, language="dafny", spec_filter_enabled=False
    )
    assert len(recs_off) == 4
    assert counts_off["implement"] == 4

    # Enabled (spec_filter_enabled=True): drops weak and vacuous, keeps strong + fn_only
    cache_path = tmp_path / "spec_cache.jsonl"
    recs_on, counts_on = build_sft_records(
        pickle_paths=[pkl],
        success_only=True,
        language="dafny",
        spec_filter_enabled=True,
        spec_min_uniqueness=0.5,
        spec_filter_workers=2,
        spec_filter_cache=cache_path,
    )
    assert len(recs_on) == 2
    assert counts_on["implement"] == 2
    kept_completions = {r["completion"][0]["content"] for r in recs_on}
    assert kept_completions == {strong_prog, fn_only_prog}
    assert cache_path.exists()

    # Composes orthogonally before top_surprisal_fraction (top 50% of 2 -> 1 strong/fn-only record)
    recs_both, _ = build_sft_records(
        pickle_paths=[pkl],
        success_only=True,
        language="dafny",
        top_surprisal_fraction=0.5,
        spec_filter_enabled=True,
        spec_min_uniqueness=0.5,
        spec_filter_workers=2,
        spec_filter_cache=cache_path,
    )
    assert len(recs_both) == 1
    assert recs_both[0]["completion"][0]["content"] in {strong_prog, fn_only_prog}
