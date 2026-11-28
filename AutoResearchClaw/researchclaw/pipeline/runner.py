"""Runs the kept stages (12 EXPERIMENT_RUN, 13 ITERATIVE_REFINE) in order, then stores lessons."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time as _time
from pathlib import Path

from researchclaw.config import RCConfig
from researchclaw.evolution import EvolutionStore, extract_lessons
from researchclaw.pipeline._helpers import _evolution_dir, _utcnow_iso
from researchclaw.pipeline.executor import StageResult, execute_stage
from researchclaw.pipeline.stages import STAGE_SEQUENCE, Stage, StageStatus

logger = logging.getLogger(__name__)

RUNNABLE_STAGES = (Stage.EXPERIMENT_RUN, Stage.ITERATIVE_REFINE)


def _build_pipeline_summary(
    *,
    run_id: str,
    results: list[StageResult],
    from_stage: Stage,
) -> dict[str, object]:
    summary: dict[str, object] = {
        "run_id": run_id,
        "stages_executed": len(results),
        "stages_done": sum(1 for item in results if item.status == StageStatus.DONE),
        "stages_paused": sum(
            1 for item in results if item.status == StageStatus.PAUSED
        ),
        "stages_blocked": sum(
            1 for item in results if item.status == StageStatus.BLOCKED_APPROVAL
        ),
        "stages_failed": sum(
            1 for item in results if item.status == StageStatus.FAILED
        ),
        "degraded": any(r.decision == "degraded" for r in results),
        "from_stage": int(from_stage),
        "final_stage": int(results[-1].stage) if results else int(from_stage),
        "final_status": results[-1].status.value if results else "no_stages",
        "generated": _utcnow_iso(),
    }
    return summary


def _write_pipeline_summary(run_dir: Path, summary: dict[str, object]) -> None:
    (run_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def _write_checkpoint(run_dir: Path, stage: Stage, run_id: str) -> None:
    """Write checkpoint atomically via temp file + rename to prevent corruption."""
    checkpoint: dict[str, object] = {
        "last_completed_stage": int(stage),
        "last_completed_name": stage.name,
        "run_id": run_id,
        "timestamp": _utcnow_iso(),
    }

    target = run_dir / "checkpoint.json"
    fd, tmp_path = tempfile.mkstemp(dir=run_dir, suffix=".tmp", prefix="checkpoint_")
    os.close(fd)
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(checkpoint, indent=2))
        Path(tmp_path).replace(target)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise


def read_checkpoint(run_dir: Path) -> Stage | None:
    """Read checkpoint and return the NEXT stage to execute, or None if no checkpoint."""
    cp_path = run_dir / "checkpoint.json"
    if not cp_path.exists():
        return None
    try:
        data = json.loads(cp_path.read_text(encoding="utf-8"))
        last_num = data.get("last_completed_stage")
        if last_num is None:
            return None
        for i, stage in enumerate(STAGE_SEQUENCE):
            if int(stage) == last_num:
                if i + 1 < len(STAGE_SEQUENCE):
                    return STAGE_SEQUENCE[i + 1]
                return None
        return None
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def resume_from_checkpoint(
    run_dir: Path, default_stage: Stage = Stage.TOPIC_INIT
) -> Stage:
    """Resolve the stage to resume from using checkpoint metadata."""
    next_stage = read_checkpoint(run_dir)
    return next_stage if next_stage is not None else default_stage


def execute_pipeline(
    *,
    run_dir: Path,
    run_id: str,
    config: RCConfig,
    from_stage: Stage = Stage.EXPERIMENT_RUN,
    to_stage: Stage | None = Stage.ITERATIVE_REFINE,
) -> list[StageResult]:
    """Execute stages sequentially from *from_stage* to *to_stage* (inclusive)."""

    results: list[StageResult] = []
    total_stages = len(STAGE_SEQUENCE)
    started = False

    for stage in STAGE_SEQUENCE:
        started = started or stage == from_stage
        if not started:
            continue
        if stage not in RUNNABLE_STAGES:
            raise RuntimeError(
                f"Stage {stage.name} is not available in this fork "
                f"(only {', '.join(s.name for s in RUNNABLE_STAGES)})"
            )

        prefix = f"[{run_id}] Stage {int(stage):02d}/{total_stages}"
        print(f"{prefix} {stage.name} — running...")
        t0 = _time.monotonic()
        result = execute_stage(
            stage, run_dir=run_dir, run_id=run_id, config=config
        )
        elapsed = _time.monotonic() - t0

        if result.status == StageStatus.DONE:
            arts = ", ".join(result.artifacts) if result.artifacts else "none"
            print(f"{prefix} {stage.name} — done ({elapsed:.1f}s) → {arts}")
        elif result.status == StageStatus.FAILED:
            err = result.error or "unknown error"
            print(f"{prefix} {stage.name} — FAILED ({elapsed:.1f}s) — {err}")
        elif result.status == StageStatus.PAUSED:
            err = result.error or "paused"
            print(f"{prefix} {stage.name} -- PAUSED ({elapsed:.1f}s) -- {err}")
        results.append(result)

        if result.status == StageStatus.DONE:
            _write_checkpoint(run_dir, stage, run_id)
        else:
            break

        if to_stage is not None and stage == to_stage:
            print(f"[{run_id}] Reached --to-stage {stage.name}, stopping pipeline.")
            break

    _write_pipeline_summary(
        run_dir,
        _build_pipeline_summary(run_id=run_id, results=results, from_stage=from_stage),
    )

    # --- Evolution: extract and store lessons ---
    try:
        lessons = extract_lessons(results, run_id=run_id, run_dir=run_dir)
        if lessons:
            EvolutionStore(_evolution_dir(run_dir, config)).append_many(lessons)
            logger.info("Extracted %d lessons from pipeline run", len(lessons))
    except Exception:  # noqa: BLE001
        logger.warning("Evolution lesson extraction failed (non-blocking)")

    return results
