from unittest.mock import MagicMock

import pytest

from rdagent.components.coder.factor_coder.evaluators import FactorEvaluatorForCoder
from rdagent.components.coder.factor_coder.factor import FactorTask


def _evaluate_execution_feedback(execution_feedback: str) -> str:
    evaluator = FactorEvaluatorForCoder(scen=None)
    implementation = MagicMock()
    implementation.execute.return_value = (execution_feedback, None)
    evaluator.value_evaluator.evaluate = MagicMock(
        return_value=("value feedback", None),
    )
    evaluator.code_evaluator.evaluate = MagicMock(return_value=("code feedback", None))
    evaluator.final_decision_evaluator.evaluate = MagicMock(
        return_value=(False, "final feedback"),
    )
    task = FactorTask("factor_name", "factor description", "factor formulation")
    return evaluator.evaluate(task, implementation).execution_feedback


@pytest.mark.offline
def test_execution_feedback_keeps_exception_named_warning() -> None:
    feedback = (
        "UserWarning: this line is only a warning\n"
        "Traceback (most recent call last):\n"
        '  File "factor.py", line 3, in <module>\n'
        "KeyError: 'warning_flag'\n"
    )

    filtered = _evaluate_execution_feedback(feedback)

    assert "KeyError: 'warning_flag'" in filtered
    assert "UserWarning: this line is only a warning" not in filtered


@pytest.mark.offline
def test_execution_feedback_keeps_promoted_warning_exception() -> None:
    feedback = (
        "Traceback (most recent call last):\n"
        '  File "factor.py", line 5, in <module>\n'
        "RuntimeWarning: divide by zero encountered in log\n"
    )

    filtered = _evaluate_execution_feedback(feedback)

    assert "RuntimeWarning: divide by zero encountered in log" in filtered


@pytest.mark.offline
def test_execution_feedback_still_drops_plain_warnings() -> None:
    feedback = "factor.py:3: RuntimeWarning: overflow encountered\n" "  value = left / right\n" "result: 1.0\n"

    filtered = _evaluate_execution_feedback(feedback)

    assert "RuntimeWarning" not in filtered
    assert "result: 1.0" in filtered
