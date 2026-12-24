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

def test_contract_updates_accepts_ensures_change():
    updates = ss.contract_updates(WEAK, STRONG)
    assert len(updates) == 1
    u = updates[0]
    assert u.method_name == "Abs"
    assert u.new_requires is None
    assert u.new_ensures == ["y >= 0", "x >= 0 ==> y == x", "x < 0 ==> y == -x"]


def test_contract_updates_ignores_comment_and_whitespace_changes():
    reformatted = STRONG.replace("// absolute value", "// |x|").replace("{ y := -x; }", "{  y := -x;  }")
    assert ss.contract_updates(WEAK, reformatted)


def test_contract_updates_allows_body_change_with_contract_change():
    [u] = ss.contract_updates(WEAK, BODY_CHANGED)
    assert u.new_ensures == ["y >= 0", "y == x || y == -x"]


def test_contract_updates_allows_new_helper_function():
    new = "function AbsF(x: int): int { if x < 0 then -x else x }\n" + WEAK.replace(
        "  ensures y >= 0\n", "  ensures y >= 0\n  ensures y == AbsF(x)\n")
    assert ss.contract_updates(WEAK, new)


def test_contract_updates_rejects_body_change_only():
    body_only = WEAK.replace("if x < 0 { y := -x; } else { y := x; }", "y := if x < 0 then -x else x;")
    with pytest.raises(ss.ContractChangeError, match="does not change any method contract"):
        ss.contract_updates(WEAK, body_only)


def test_contract_updates_rejects_no_change():
    with pytest.raises(ss.ContractChangeError):
        ss.contract_updates(WEAK, WEAK)


@pytest.mark.parametrize("old, new, match", [
    # changing an existing function (its contract or its body)
    ("function F(x: int): int\n{\n  x + 1\n}\n" + WEAK,
     "function F(x: int): int\n  ensures F(x) > x\n{\n  x + 1\n}\n" + STRONG, "existing functions"),
    ("function F(x: int): int\n{\n  x + 1\n}\n" + WEAK,
     "function F(x: int): int\n{\n  x + 2\n}\n" + STRONG, "existing functions"),
    # removing an existing predicate
    ("predicate P(x: int) { x > 0 }\n" + WEAK, STRONG, "existing functions"),
    # changing a method signature
    (WEAK, STRONG.replace("returns (y: int)", "returns (y: nat)"), "signatures"),
    # adding a method
    (WEAK, STRONG + "\nmethod Extra() returns (r: int) ensures r == 0 { r := 0; }\n", "adds or removes methods"),
])
def test_contract_updates_rejects_disallowed_changes(old, new, match):
    with pytest.raises(ss.ContractChangeError, match=match):
        ss.contract_updates(old, new)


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
        self.prompts = []

    def __or__(self, _parser):
        return self

    def invoke(self, msgs):
        self.calls += 1
        self.prompts.append(msgs[-1].content)
        return self.response


_OUTPUTS = {
    VerificationOutcome.SUCCESS: "\nDafny program verifier finished with 1 verified, 0 errors\n",
    VerificationOutcome.GOAL_UNPROVEN: "abs.dfy(4,0): Error: a postcondition could not be proved on this"
                                       " return path\n\nDafny program verifier finished with 0 verified, 1 error\n",
    VerificationOutcome.FAIL: "abs.dfy(3,10): Error: unresolved identifier: z\n"
                              "1 resolution/type errors detected in abs.dfy\n",
}
PROOF_FAIL = "abs.dfy(5,4): Error: assertion might not hold\n\nDafny program verifier finished with 0 verified, 1 error\n"


class _FakeBackend:
    prompt_builder = DafnyPromptBuilder()

    def __init__(self, outcome=VerificationOutcome.SUCCESS, stdout=None):
        self.outcome = outcome
        self.stdout = stdout if stdout is not None else _OUTPUTS[outcome]

    def verify(self, _prog):
        return VerificationOutput(outcome=self.outcome, status=0, stdout=self.stdout, stderr="")


class _G2:
    def __init__(self, passed=True):
        self.passed = passed
        self.reason = "ok" if passed else "postcondition retreat"


def _make_worker(monkeypatch, *, candidate=STRONG, verify=VerificationOutcome.SUCCESS,
                 g2=True, diag=None, stdout=None):
    llm = _FakeLLM("<diff>")
    w = ss.SpecStrengthener(llm=llm, max_attempts=2)
    w._backend = _FakeBackend(verify, stdout)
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
    (dict(candidate=STRONG.replace("returns (y: int)", "returns (y: nat)")), "disallowed_change"),
    (dict(verify=VerificationOutcome.FAIL), "verification: FAIL: abs.dfy(3,10): Error: unresolved"),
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


def test_worker_retry_prompt_includes_previous_rejection(monkeypatch):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        w, llm = _make_worker(monkeypatch, g2=False)
        await w.work(agenda, fuel=2)

        assert llm.calls == 2
        assert "Previous attempts" not in llm.prompts[0]
        assert "Previous attempts on this program were rejected" in llm.prompts[1]
        assert "postcondition retreat" in llm.prompts[1]

    asyncio.run(run())


@pytest.mark.parametrize("verify, stdout, outcome", [
    (VerificationOutcome.GOAL_UNPROVEN, None, "GOAL_UNPROVEN"),
    # failing assert: the backend says FAIL, but the program resolved
    (VerificationOutcome.FAIL, PROOF_FAIL, "FAIL"),
])
def test_worker_hands_unproven_strengthening_to_fixer(monkeypatch, verify, stdout, outcome):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        w, llm = _make_worker(monkeypatch, verify=verify, stdout=stdout)
        await w.work(agenda, fuel=1)

        st = agenda._status[tid]
        assert st.work_status == WorkStatus.DONE
        assert st.worker_notes["spec"] == "handed_to_fixer"
        cand_path = st.worker_notes["candidate"]
        cand = await agenda.get_object(cand_path)
        assert cand.content.decode() == STRONG
        assert cand.properties["verification_outcome"] == outcome
        assert "Error" in cand.properties["verification_stdout"]
        assert cand.properties["strengthen_candidate_of"] == snap
        assert cand.properties["parent_idea"] == "ideas/abs"
        assert cand.interestingness == 2.0

        repairs = [t for t in agenda._tasks.values() if t.type == "repair"]
        assert len(repairs) == 1 and repairs[0].properties["program"] == cand_path

        # Live program and dataset untouched; no success distill example.
        assert (await agenda.get_object("programs/abs.dfy")).content.decode() == WEAK
        assert list(_objects(agenda, "dataset/")) == [snap]
        assert not _objects(agenda, "distil/")

    asyncio.run(run())


@pytest.mark.parametrize("kwargs", [
    dict(g2=False),
    dict(diag={WEAK: [_ms("Abs", "non_unique")], STRONG: [_ms("Abs", "non_unique")]}),
])
def test_worker_does_not_hand_non_strengthening_to_fixer(monkeypatch, kwargs):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        w, _ = _make_worker(monkeypatch, verify=VerificationOutcome.GOAL_UNPROVEN, **kwargs)
        await w.work(agenda, fuel=1)

        assert agenda._status[tid].work_status == WorkStatus.ATTEMPTED
        assert not [t for t in agenda._tasks.values() if t.type == "repair"]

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


def test_worker_hands_off_to_custom_task_type(monkeypatch):
    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        snap, tid = await _setup(agenda)
        w, _ = _make_worker(monkeypatch, verify=VerificationOutcome.GOAL_UNPROVEN)
        w._handoff_task_type = "repair-strengthen"
        await w.work(agenda, fuel=1)

        types = sorted(t.type for t in agenda._tasks.values() if t.type != "strengthen")
        assert types == ["repair-strengthen"]

    asyncio.run(run())


def test_llm_fixer_claims_only_its_task_type():
    from worker.llm_fixer import LLMFixer

    async def run():
        agenda = LocalAgenda(checkpoint_path=None)
        await agenda.create_object(Object(path="programs/abs.dfy", type="dafny-program",
                                          content=WEAK.encode()))
        tid = await agenda.add_task(Task(id="rep", type="repair",
                                         properties={"program": "programs/abs.dfy"}))
        llm = _FakeLLM("<diff>")
        fixer = LLMFixer(llm=llm, task_type="repair-strengthen")
        await fixer.work(agenda, fuel=1)

        assert llm.calls == 0
        assert agenda._status[tid].work_status == WorkStatus.NEW

    asyncio.run(run())


def test_strengthen_prompt_says_keep_existing_ensures():
    msgs = DafnyPromptBuilder().strengthen(program=WEAK, notes="- method `Abs`: ...",
                                           example_before="a", example_diff="b", example_after="c")
    assert "Keep EVERY existing `ensures` clause" in msgs[0]["content"]
