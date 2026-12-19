"""Tests for the SpecDisco strengthener worker (no Dafny or LLM calls needed).

Dafny-dependent pieces (SpecDisco diagnostics, G2 check, verification) are
replaced with fakes; contract parsing uses SpecDisco's real parser.
"""

import asyncio
import json

import pytest

from worker.spec_strengthener import ensure_specdisco_importable

try:
    ensure_specdisco_importable()
except ImportError:
    pytest.skip("specdisco not available", allow_module_level=True)

from specdisco.measure import MethodStrength

from agenda import LocalAgenda, Object, Task, WorkStatus
from language import VerificationOutcome, VerificationOutput
from language.dafny.prompt import DafnyPromptBuilder
import worker.spec_strengthener as ss


WEAK = """\
// absolute value
method Abs(x: int) returns (y: int)
  ensures y >= 0
{
  if x < 0 { y := -x; } else { y := x; }
}
"""

STRONG = """\
// absolute value
method Abs(x: int) returns (y: int)
  ensures y >= 0
  ensures x >= 0 ==> y == x
  ensures x < 0 ==> y == -x
{
  if x < 0 { y := -x; } else { y := x; }
}
"""

BODY_CHANGED = """\
// absolute value
method Abs(x: int) returns (y: int)
  ensures y >= 0
  ensures y == x || y == -x
{
  y := if x < 0 then -x else x;
}
"""


def _ms(name, uniqueness="unique", vacuity="non_vacuous", unconstrained=False):
    return MethodStrength(
        name=name, qualified_name=name, enclosing_kind=None,
        num_requires=0, num_ensures=1, num_returns=1,
        unconstrained_return=unconstrained, eligible=True,
        vacuity=vacuity, uniqueness=uniqueness,
    )


# --- pure helpers -----------------------------------------------------------

def test_contract_only_updates_accepts_ensures_change():
    updates = ss.contract_only_updates(WEAK, STRONG)
    assert len(updates) == 1
    u = updates[0]
    assert u.method_name == "Abs"
    assert u.new_requires is None
    assert u.new_ensures == ["y >= 0", "x >= 0 ==> y == x", "x < 0 ==> y == -x"]


def test_contract_only_updates_ignores_comment_and_whitespace_changes():
    reformatted = STRONG.replace("// absolute value", "// |x|").replace("{ y := -x; }", "{  y := -x;  }")
    assert ss.contract_only_updates(WEAK, reformatted)


def test_contract_only_updates_rejects_body_change():
    with pytest.raises(ss.ContractChangeError):
        ss.contract_only_updates(WEAK, BODY_CHANGED)


def test_contract_only_updates_rejects_no_change():
    with pytest.raises(ss.ContractChangeError):
        ss.contract_only_updates(WEAK, WEAK)


def test_contract_only_updates_rejects_function_contract_change():
    old = "function F(x: int): int\n{\n  x + 1\n}\n"
    new = "function F(x: int): int\n  ensures F(x) > x\n{\n  x + 1\n}\n"
    with pytest.raises(ss.ContractChangeError):
        ss.contract_only_updates(old, new)


def test_weakness_notes_name_methods_and_returns():
    methods = [_ms("Abs", uniqueness="non_unique"), _ms("Ok")]
    notes = ss.format_weakness_notes(methods, WEAK)
    assert "`Abs`" in notes and "different results" in notes
    assert "`Ok`" not in notes

    notes = ss.format_weakness_notes([_ms("Abs", uniqueness="non_unique", unconstrained=True)], WEAK)
    assert "`y`" in notes


def test_is_improvement():
    weak = [_ms("A", "non_unique"), _ms("B", "unique")]
    assert ss.is_improvement(weak, [_ms("A", "unique"), _ms("B", "unique")])[0]
    # no gain
    assert not ss.is_improvement(weak, weak)[0]
    # gains A but loses B
    assert not ss.is_improvement(weak, [_ms("A", "unique"), _ms("B", "non_unique")])[0]
    # becomes vacuous
    assert not ss.is_improvement(
        weak, [_ms("A", "unique"), _ms("B", "unique"), _ms("C", "vacuous", vacuity="vacuous")]
    )[0]


# --- worker flow with fakes -------------------------------------------------

class _FakeLLM:
    """Minimal runnable: `llm | parser` and `.invoke(msgs)`."""

    def __init__(self, response: str):
        self.response = response
        self.calls = 0

    def __or__(self, _parser):
        return self

    def invoke(self, _msgs):
        self.calls += 1
        return self.response


class _FakeBackend:
    prompt_builder = DafnyPromptBuilder()

    def __init__(self, outcome=VerificationOutcome.SUCCESS):
        self.outcome = outcome

    def verify(self, _prog):
        return VerificationOutput(outcome=self.outcome, status=0, stdout="0 errors", stderr="")


class _G2:
    def __init__(self, passed=True):
        self.passed = passed
        self.reason = "ok" if passed else "postcondition retreat"


def _make_worker(monkeypatch, *, candidate=STRONG, verify=VerificationOutcome.SUCCESS,
                 g2=True, diag=None):
    llm = _FakeLLM("<diff>")
    w = ss.SpecStrengthener(llm=llm, max_attempts=2)
    w._backend = _FakeBackend(verify)
    w._check_g2 = lambda *a, **k: _G2(g2)
    diag = diag or {
        WEAK: [_ms("Abs", "non_unique")],
        STRONG: [_ms("Abs", "unique")],
    }
    w._diagnose = lambda src, time_limit: diag[src]
    monkeypatch.setattr(ss, "apply_text_diff", lambda base, diff: candidate)
    return w, llm


async def _setup(agenda: LocalAgenda, source: str = WEAK):
    await agenda.create_object(Object(path="programs/abs.dfy", type="dafny-program",
                                      content=source.encode()))
    snap = await agenda.create_object(Object(path="dataset/abs.dfy", type="dafny-program",
                                             parents=["programs/abs.dfy"], content=source.encode(),
                                             properties={"verification_status": "success",
                                                         "parent_idea": "ideas/abs"}))
    tid = await agenda.add_task(Task(id="str", type="strengthen",
                                     properties={"program": "programs/abs.dfy", "snapshot": snap}))
    return snap, tid


def _objects(agenda, prefix):
    return {p: o for p, o in agenda._objects.items() if p.startswith(prefix)}


def test_worker_accepts_and_updates_in_place(monkeypatch):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        w, llm = _make_worker(monkeypatch)
        await w.work(agenda, fuel=1)

        assert llm.calls == 1
        assert agenda._status[tid].work_status == WorkStatus.DONE
        assert agenda._status[tid].worker_notes["in_place"] is True
        assert (await agenda.get_object("programs/abs.dfy")).content.decode() == STRONG

        ds = [o for p, o in _objects(agenda, "dataset/").items() if p != snap]
        assert len(ds) == 1 and ds[0].content.decode() == STRONG
        assert ds[0].properties["strengthened_from"] == snap
        assert ds[0].properties["parent_idea"] == "ideas/abs"
        assert agenda._objects[snap].properties["specdisco"]["weak_methods"] == ["Abs"]

        ex = [json.loads(o.content) for o in _objects(agenda, "distil/").values()]
        assert len(ex) == 1
        assert ex[0]["prompt"] == "strengthen" and ex[0]["outcome"] == "success"
        assert ex[0]["arguments"]["program"] == WEAK and "`Abs`" in ex[0]["arguments"]["notes"]

    asyncio.run(run())


def test_worker_does_not_overwrite_moved_program(monkeypatch):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        extended = WEAK + "\nmethod Other() {}\n"
        await agenda.update_object("programs/abs.dfy", new_content=extended.encode())
        w, _ = _make_worker(monkeypatch)
        await w.work(agenda, fuel=1)

        assert agenda._status[tid].work_status == WorkStatus.DONE
        assert agenda._status[tid].worker_notes["in_place"] is False
        assert (await agenda.get_object("programs/abs.dfy")).content.decode() == extended
        assert any(o.content.decode() == STRONG for o in _objects(agenda, "dataset/").values())

    asyncio.run(run())


def test_worker_skips_llm_for_strong_spec(monkeypatch):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda, STRONG)
        w, llm = _make_worker(monkeypatch)
        await w.work(agenda, fuel=1)

        assert llm.calls == 0
        assert agenda._status[tid].work_status == WorkStatus.DONE
        assert agenda._status[tid].worker_notes["spec"] == "strong"
        assert not _objects(agenda, "distil/")

    asyncio.run(run())


@pytest.mark.parametrize("kwargs, reason", [
    (dict(candidate=BODY_CHANGED), "non_contract_change"),
    (dict(verify=VerificationOutcome.GOAL_UNPROVEN), "verification"),
    (dict(g2=False), "g2"),
    (dict(diag={WEAK: [_ms("Abs", "non_unique")], STRONG: [_ms("Abs", "non_unique")]}), "no_improvement"),
])
def test_worker_rejects_then_fails_after_max_attempts(monkeypatch, kwargs, reason):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        w, llm = _make_worker(monkeypatch, **kwargs)

        await w.work(agenda, fuel=1)
        st = agenda._status[tid]
        assert st.work_status == WorkStatus.ATTEMPTED
        assert st.worker_notes["strengthen_failures"][0].startswith(reason)

        await w.work(agenda, fuel=1)
        assert st.work_status == WorkStatus.FAILED
        assert len(st.worker_notes["strengthen_failures"]) == 2

        # Program untouched, no new dataset object, no success distill example.
        assert (await agenda.get_object("programs/abs.dfy")).content.decode() == WEAK
        assert list(_objects(agenda, "dataset/")) == [snap]
        assert not _objects(agenda, "distil/")

    asyncio.run(run())


def test_build_sft_records_includes_strengthen(tmp_path):
    import pickle
    from distill import build_sft_records

    ex = {"prompt": "strengthen",
          "arguments": {"program": WEAK, "notes": "- method `Abs`: ..."},
          "response": "@@ ensures y >= 0 @@\n+   ensures x >= 0 ==> y == x",
          "outcome": "success"}
    obj = Object(path="distil/example.json", type="distill-example",
                 content=json.dumps(ex).encode())
    pkl = tmp_path / "a.pkl"
    pkl.write_bytes(pickle.dumps({"objects": {obj.path: obj}}))

    records, counts = build_sft_records([pkl], success_only=True, language="dafny")
    assert counts["strengthen"] == 1
    user = records[0]["prompt"][-1]["content"]
    assert WEAK in user and "`Abs`" in user
