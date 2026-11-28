"""LLM integration — ACP agent client only (acpx → Codex/Claude/…)."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from researchclaw.config import RCConfig
    from researchclaw.llm.acp_client import ACPClient


def create_llm_client(config: RCConfig) -> ACPClient:
    if config.llm.provider != "acp":
        raise RuntimeError(
            f"This fork only supports llm.provider 'acp' (got {config.llm.provider!r})"
        )
    from researchclaw.llm.acp_client import ACPClient as _ACP

    return _ACP.from_rc_config(config)
