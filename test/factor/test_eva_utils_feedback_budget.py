from types import SimpleNamespace

import pytest

from rdagent.components.coder.factor_coder import eva_utils as ev

pytestmark = pytest.mark.offline


class _Template:
    """Minimal stand-in for the prompt template: the user prompt is the feedback itself."""

    def __init__(self, name: str):
        pass

    def r(self, **kwargs):
        if "execution_feedback" in kwargs:
            return "USER::" + kwargs["execution_feedback"]
        return "SYSTEM"


class _CountingBackend:
    """Counts one token per character and records the length of every submitted prompt."""

    chat_token_limit = 1500

    def __init__(self):
        self.submitted = []

    def build_messages_and_calculate_token(self, user_prompt, system_prompt):
        return len(user_prompt)

    def build_messages_and_create_chat_completion(self, user_prompt, system_prompt, **kwargs):
        self.submitted.append(len(user_prompt))
        return '{"final_decision": false, "final_feedback": "offline"}'


def _evaluate(stage, backend, feedback_size):
    args = dict(
        target_task=SimpleNamespace(get_task_information=lambda: "factor"),
        execution_feedback="a" * feedback_size,
    )
    if stage == "code":
        ev.FactorCodeEvaluator(scen=None).evaluate(implementation=SimpleNamespace(all_codes="x = 1"), **args)
    else:
        ev.FactorFinalDecisionEvaluator(scen=None).evaluate(code_feedback="", value_feedback="", **args)


@pytest.mark.parametrize("stage", ["code", "final"])
@pytest.mark.parametrize("feedback_size", [512_000, 1_024_000])
def test_evaluator_renders_the_last_feedback_reduction(monkeypatch, stage, feedback_size):
    backend = _CountingBackend()
    monkeypatch.setattr(ev, "T", _Template)
    monkeypatch.setattr(ev, "APIBackend", lambda **kwargs: backend)

    _evaluate(stage, backend, feedback_size)

    # 1,024,000 characters only fit the 1,500 token budget after the tenth reduction.
    assert backend.submitted == [1006]


@pytest.mark.parametrize("stage", ["code", "final"])
def test_evaluator_rejects_feedback_that_still_exceeds_the_budget(monkeypatch, stage):
    backend = _CountingBackend()
    monkeypatch.setattr(ev, "T", _Template)
    monkeypatch.setattr(ev, "APIBackend", lambda **kwargs: backend)

    with pytest.raises(ValueError, match="exceeds"):
        _evaluate(stage, backend, 2_048_000)

    assert backend.submitted == []
