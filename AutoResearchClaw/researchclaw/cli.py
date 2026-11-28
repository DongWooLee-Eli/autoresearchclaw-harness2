"""ResearchClaw CLI — this fork only runs stages 12 (EXPERIMENT_RUN) and 13 (ITERATIVE_REFINE)."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from researchclaw.config import CONFIG_SEARCH_ORDER, RCConfig, resolve_config_path


def _generate_run_id(topic: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    topic_hash = hashlib.sha256(topic.encode()).hexdigest()[:6]
    return f"rc-{ts}-{topic_hash}"


def cmd_run(args: argparse.Namespace) -> int:
    config_path = resolve_config_path(args.config)
    if config_path is None or not config_path.exists():
        print(
            f"Error: config file not found: {config_path or ', '.join(CONFIG_SEARCH_ORDER)}",
            file=sys.stderr,
        )
        return 1
    config = RCConfig.load(config_path, check_paths=False)

    from researchclaw.pipeline.runner import execute_pipeline
    from researchclaw.pipeline.stages import Stage

    try:
        from_stage = Stage[args.from_stage.upper()]
        to_stage = Stage[args.to_stage.upper()]
    except KeyError as exc:
        print(f"Error: unknown stage {exc}", file=sys.stderr)
        return 1
    if int(to_stage) < int(from_stage):
        print("Error: --to-stage must not precede --from-stage", file=sys.stderr)
        return 1

    # --- LLM Preflight ---
    if not args.skip_preflight:
        from researchclaw.llm import create_llm_client

        client = create_llm_client(config)
        print("Preflight check...", end=" ", flush=True)
        ok, msg = client.preflight()
        if ok:
            print(msg)
        else:
            print(f"FAILED — {msg}", file=sys.stderr)
            return 1

    # The run directory must already hold the starting code (stage-10/experiment/)
    # and stage-11/schedule.json; see the stage contracts.
    run_id = _generate_run_id(config.research.topic)
    run_dir = Path(args.output)
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / "config.yaml")

    from researchclaw import __version__

    print(f"ResearchClaw v{__version__} — Starting pipeline")
    print(f"  Run ID:  {run_id}")
    print(f"  Topic:   {config.research.topic}")
    print(f"  Output:  {run_dir}")
    print(f"  From:    Stage {int(from_stage)}: {from_stage.name}")
    print(f"  To:      Stage {int(to_stage)}: {to_stage.name}")
    print()

    results = execute_pipeline(
        run_dir=run_dir,
        run_id=run_id,
        config=config,
        from_stage=from_stage,
        to_stage=to_stage,
    )

    done = sum(1 for r in results if r.status.value == "done")
    paused = sum(1 for r in results if r.status.value == "paused")
    failed = sum(1 for r in results if r.status.value == "failed")
    if paused:
        print(
            f"\nPipeline paused: {done}/{len(results)} stages done, "
            f"{paused} paused, {failed} failed"
        )
    else:
        print(f"\nPipeline complete: {done}/{len(results)} stages done, {failed} failed")
    return 0 if failed == 0 and paused == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="researchclaw",
        description="ResearchClaw (refine-only fork) — experiment run + iterative refinement",
    )
    sub = parser.add_subparsers(dest="command")
    run_p = sub.add_parser("run", help="Run stage 12 and/or 13 on an existing run directory")
    run_p.add_argument(
        "--config", "-c", default=None,
        help="Config file (default: auto-detect config.arc.yaml or config.yaml)",
    )
    run_p.add_argument("--output", "-o", required=True, help="Run directory")
    run_p.add_argument("--from-stage", default="EXPERIMENT_RUN")
    run_p.add_argument("--to-stage", default="ITERATIVE_REFINE")
    run_p.add_argument("--skip-preflight", action="store_true", help="Skip LLM preflight check")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
