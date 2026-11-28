"""Factory for the experiment sandbox (local subprocess only in this fork)."""

from __future__ import annotations

from pathlib import Path

from researchclaw.config import ExperimentConfig
from researchclaw.experiment.sandbox import ExperimentSandbox, SandboxProtocol


def create_sandbox(config: ExperimentConfig, workdir: Path) -> SandboxProtocol:
    if config.mode != "sandbox":
        raise RuntimeError(
            f"Unsupported experiment mode for create_sandbox(): {config.mode}"
        )
    return ExperimentSandbox(config.sandbox, workdir)
