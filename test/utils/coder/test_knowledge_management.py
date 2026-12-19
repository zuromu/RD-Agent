"""Regression tests for zero-valued retrieval limits in CoSTEER knowledge queries."""

from unittest import mock

from rdagent.components.coder.CoSTEER import knowledge_management as km
from rdagent.components.coder.CoSTEER.config import CoSTEERSettings
from rdagent.components.coder.CoSTEER.knowledge_management import (
    CoSTEERQueriedKnowledgeV2,
    CoSTEERRAGStrategyV2,
)

TASK_INFO = "task info"


class _FakeFeedback:
    def __init__(self, return_checking: bool | None = None, final_decision_based_on_gt: bool | None = None) -> None:
        self.return_checking = return_checking
        self.final_decision_based_on_gt = final_decision_based_on_gt


class _FakeKnowledge:
    def __init__(self, final_decision_based_on_gt: bool | None = None, return_checking: bool | None = None) -> None:
        self.feedback = _FakeFeedback(return_checking, final_decision_based_on_gt)


class _FakeTask:
    def get_task_information(self) -> str:
        return TASK_INFO


class _FakeEvo:
    def __init__(self) -> None:
        self.sub_tasks = [_FakeTask()]


class _FakeSuccessNode:
    def __init__(self, node_id: str) -> None:
        self.id = node_id
        self.label = "task_success_implement"


class _FakeKnowledgeBase:
    def __init__(self) -> None:
        gt_knowledge = _FakeKnowledge(final_decision_based_on_gt=True)
        self.success_task_to_knowledge_dict = {
            "other task": _FakeKnowledge(final_decision_based_on_gt=False),
            "another task": _FakeKnowledge(final_decision_based_on_gt=False),
        }
        self.task_to_component_nodes = {TASK_INFO: ["component"]}
        self.working_trace_knowledge = {
            TASK_INFO: [
                _FakeKnowledge(return_checking=False),
                _FakeKnowledge(return_checking=True),
                _FakeKnowledge(return_checking=False),
            ],
        }
        self.node_to_implementation_knowledge_dict = {"gt-node": gt_knowledge}

    def graph_query_by_node(self, node: str, step: int, constraint_labels: list[str], block: bool) -> list:
        if step == 1:
            return ["task description 1", "task description 2", "task description 3"]
        return [_FakeSuccessNode("gt-node")]


def _strategy() -> CoSTEERRAGStrategyV2:
    strategy = CoSTEERRAGStrategyV2(settings=CoSTEERSettings())
    strategy.knowledgebase = _FakeKnowledgeBase()
    return strategy


def test_former_trace_query_with_zero_limit_returns_no_traces() -> None:
    queried = CoSTEERQueriedKnowledgeV2(success_task_to_knowledge_dict={})

    _strategy().former_trace_query(_FakeEvo(), queried, v2_query_former_trace_limit=0)

    former_traces, latest_attempt = queried.task_to_former_failed_traces[TASK_INFO]
    assert former_traces == []
    assert latest_attempt is None


def test_component_query_with_zero_limit_returns_no_knowledge() -> None:
    queried = CoSTEERQueriedKnowledgeV2(success_task_to_knowledge_dict={})

    with mock.patch.object(km, "calculate_embedding_distance_between_str_list", return_value=[[0.2, 0.8]]):
        _strategy().component_query(_FakeEvo(), queried, v2_query_component_limit=0)

    assert queried.task_to_similar_task_successful_knowledge[TASK_INFO] == []
