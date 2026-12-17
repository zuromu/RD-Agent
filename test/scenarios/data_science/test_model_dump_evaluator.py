from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rdagent.components.coder.data_science.share import eval as mod


@pytest.mark.offline
@pytest.mark.parametrize("suffix", ["/data.csv", "_cache/data.csv"])
def test_trace_path_matching_uses_path_boundaries(tmp_path: Path, suffix: str) -> None:
    (tmp_path / "models").mkdir()
    (tmp_path / "models/model.bin").write_bytes(b"example")

    data = tmp_path / "data"
    data.mkdir()
    (data / "data.csv").write_text("a\n1\n")

    root = Path(mod.T("scenarios.data_science.share:scen.input_path").r()).resolve()

    trace = f'openat(AT_FDCWD, "{root}{suffix}", O_RDONLY) = 5'
    (tmp_path / "trace.log").write_text(trace + "\n")

    scen = SimpleNamespace(
        debug_path=str(data),
        real_debug_timeout=lambda: 10,
    )

    workspace = SimpleNamespace(
        workspace_path=tmp_path,
        execute=lambda **_: "",
    )

    with patch.object(mod, "get_ds_env", return_value=object()):
        result = mod.ModelDumpEvaluator(scen, "sample").evaluate(None, workspace, None)

    assert result.final_decision is False
