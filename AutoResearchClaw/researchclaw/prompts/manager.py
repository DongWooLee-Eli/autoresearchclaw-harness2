"""PromptManager — the stage-13 prompts with optional YAML overrides."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from researchclaw.prompts.shared import _DEFAULT_SUB_PROMPTS

logger = logging.getLogger(__name__)


def _render(template: str, variables: dict[str, str]) -> str:
    """Replace ``{var_name}`` placeholders; unknown placeholders are left as-is."""

    def _replacer(match: re.Match[str]) -> str:
        key = match.group(1)
        return str(variables[key]) if key in variables else match.group(0)

    return re.sub(r"\{(\w+)\}", _replacer, template)


@dataclass(frozen=True)
class RenderedPrompt:
    """Fully rendered prompt ready for ``llm.chat()``."""

    system: str
    user: str
    json_mode: bool = False
    max_tokens: int | None = None


class PromptManager:
    """Prompts ``iterative_improve`` and ``iterative_repair``.

    *overrides_path* is a YAML file whose ``sub_prompts.<name>.{system,user}``
    entries replace the defaults.
    """

    def __init__(self, overrides_path: str | Path | None = None) -> None:
        self._sub_prompts: dict[str, dict[str, Any]] = {
            k: dict(v) for k, v in _DEFAULT_SUB_PROMPTS.items()
        }
        if overrides_path:
            self._load_overrides(Path(overrides_path))

    def _load_overrides(self, path: Path) -> None:
        if not path.exists():
            logger.warning("Prompts file not found: %s — using defaults", path)
            return
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            logger.warning("Bad prompts YAML %s: %s — using defaults", path, exc)
            return
        for sub_name, sub_data in (data.get("sub_prompts") or {}).items():
            if sub_name in self._sub_prompts and isinstance(sub_data, dict):
                self._sub_prompts[sub_name].update(sub_data)
        logger.info("Loaded prompt overrides from %s", path)

    def sub_prompt(self, name: str, **kwargs: Any) -> RenderedPrompt:
        entry = self._sub_prompts[name]
        kw = {k: str(v) for k, v in kwargs.items()}
        return RenderedPrompt(
            system=_render(entry["system"], kw),
            user=_render(entry["user"], kw),
        )
