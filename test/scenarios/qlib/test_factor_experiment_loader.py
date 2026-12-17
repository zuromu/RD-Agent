import json
from pathlib import Path

from rdagent.components.benchmark.eval_method import TestCases
from rdagent.scenarios.qlib.factor_experiment_loader.json_loader import (
    FactorTestCaseLoaderFromJsonFile,
)


def _write_cases(path: Path, factor_name: str) -> Path:
    path.write_text(
        json.dumps(
            {
                factor_name: {
                    "description": factor_name,
                    "formulation": "1",
                    "variables": {},
                    "gt_code": "import pandas as pd",
                },
            },
        ),
        encoding="utf-8",
    )
    return path


def _names(test_cases: TestCases) -> list[str]:
    return [case.target_task.factor_name for case in test_cases]


def test_each_json_load_returns_independent_test_cases(tmp_path: Path) -> None:
    alpha = FactorTestCaseLoaderFromJsonFile().load(_write_cases(tmp_path / "alpha.json", "alpha"))
    beta = FactorTestCaseLoaderFromJsonFile().load(_write_cases(tmp_path / "beta.json", "beta"))

    assert _names(alpha) == ["alpha"]
    assert _names(beta) == ["beta"]


def test_reloading_the_same_file_does_not_accumulate_cases(tmp_path: Path) -> None:
    loader = FactorTestCaseLoaderFromJsonFile()
    path = _write_cases(tmp_path / "beta.json", "beta")

    first = loader.load(path)
    second = loader.load(path)

    assert _names(first) == ["beta"]
    assert _names(second) == ["beta"]
