from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .artifacts import ArtifactPaths
from .config import ResolvedConfig, dump_yaml_text
from .provenance import build_run_provenance


@dataclass(slots=True)
class RunContext:
    config: ResolvedConfig
    logger: logging.Logger
    run_root: Path = field(init=False)
    artifacts: ArtifactPaths = field(init=False)
    _prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.run_root = self.config.run_root
        self.artifacts = ArtifactPaths(self.run_root)

    def prepare(self) -> None:
        if self._prepared:
            return

        if self.config.resume and self.config.overwrite:
            raise ValueError("--resume and --overwrite are mutually exclusive")

        if self.run_root.exists():
            if self.config.overwrite:
                self.logger.info("Overwriting existing run root at %s", self.run_root)
                if self.run_root.is_dir():
                    shutil.rmtree(self.run_root)
                else:
                    self.run_root.unlink()
            elif not self.config.resume:
                raise FileExistsError(
                    f"Run root already exists: {self.run_root}. Use --resume or --overwrite to continue."
                )
            else:
                self.logger.info("Reusing existing run root at %s", self.run_root)
        else:
            self.logger.info("Creating run root at %s", self.run_root)

        self.run_root.mkdir(parents=True, exist_ok=True)
        for directory in self.artifacts.required_directories():
            directory.mkdir(parents=True, exist_ok=True)

        self._prepared = True

    def write_yaml_file(self, path: Path, data: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dump_yaml_text(data), encoding="utf-8")

    def write_bootstrap_files(self, cli_command: str) -> None:
        self.prepare()
        self.write_yaml_file(self.artifacts.resolved_config, self.config.to_dict())
        self.artifacts.cli_command.write_text(f"{cli_command}\n", encoding="utf-8")
        self.artifacts.provenance.write_text(
            build_run_provenance(
                config=self.config,
                cli_command=cli_command,
                repo_root=Path.cwd(),
            ),
            encoding="utf-8",
        )
        self.logger.info("Wrote bootstrap config to %s", self.artifacts.resolved_config)
        self.logger.info("Wrote CLI command to %s", self.artifacts.cli_command)
        self.logger.info("Wrote provenance to %s", self.artifacts.provenance)

    def write_stage_status(self, stage_name: str, status: str) -> None:
        path = self.artifacts.stage_status_path(stage_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{status.strip()}\n", encoding="utf-8")

    def stage_status(self, stage_name: str) -> str | None:
        path = self.artifacts.stage_status_path(stage_name)
        if not path.exists():
            return None
        return path.read_text(encoding="utf-8").strip()

    def stage_is_complete(self, stage_name: str) -> bool:
        return self.stage_status(stage_name) == "complete"
