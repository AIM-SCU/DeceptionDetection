from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unified_baseline.artifacts import ArtifactPaths


def test_artifact_paths_follow_the_agreed_layout(tmp_path: Path) -> None:
    run_root = tmp_path / "run_001"
    artifacts = ArtifactPaths(run_root)

    assert artifacts.resolved_config == run_root / "config" / "resolved_config.yaml"
    assert artifacts.cli_command == run_root / "config" / "cli_command.txt"
    assert artifacts.exemplar_split == run_root / "splits" / "exemplar.csv"
    assert artifacts.train_split == run_root / "splits" / "train.csv"
    assert artifacts.test_split == run_root / "splits" / "test.csv"
    assert artifacts.split_summary == run_root / "splits" / "split_summary.yaml"
    assert artifacts.run_summary == run_root / "aggregate" / "run_summary.yaml"
    assert artifacts.stage_status_path("load_and_split") == run_root / "stages" / "load_and_split" / "status.txt"
