"""meta-train: Harness²로 AutoResearchClaw의 harness 하나를 과제 순서대로 이어서 고친다.

과제 i는 과제 i-1에서 선택된 harness에서 출발한다(첫 과제는 h0). library도 같이 쌓인다.
마지막 과제 뒤의 harness가 <이름>/final-harness/ 에 남는다. meta-test는 meta-test.sh.
사용: PYTHONPATH=<저장소>/harness2 python3.12 run.py <이름> <과제...> [--k 3] [--mode sequential]"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter import ARC_RUNS, ArcAdapter, CodexProposer  # noqa: E402

from harness2.core import library as library_store  # noqa: E402
from harness2.core.schedule import mode_token, run_task  # noqa: E402


def chosen_harness(runs_root: Path, task: str, mode: str) -> Path | None:
    """과제에서 선택된 harness 폴더. 아직 안 끝났거나 출발 harness가 그대로 선택됐으면 None."""
    for summary in runs_root.glob(f"*/{task}/summary.json"):
        sel = json.loads(summary.read_text()).get("selections", {}).get(mode) or {}
        if sel.get("chosen_run_id") and not sel.get("chosen_tree_is_base"):
            ns, _, label = sel["chosen_run_id"].split("/")
            return runs_root / ns / task / "harnesses" / label
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("tasks", nargs="+")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--mode", choices=("parallel", "sequential"), default="sequential")
    args = ap.parse_args()
    root = ARC_RUNS / "h2-runs" / args.name
    adapter = ArcAdapter(root, args.tasks)
    prop = CodexProposer(adapter.spec.channels["proposer"], audit_dir=root / "_audit")
    mode = mode_token(args.mode)
    domain = adapter.domain_of(args.tasks[0])
    lib = library_store.Library(
        root=root / "library" / f"k{args.k}" / mode, domain=domain,
        surface=adapter.substrate.surface(),
    )
    current = root / "h0"
    for i, task in enumerate(args.tasks):
        # 재시작해도 같은 출발점이 되도록, 출발 harness를 매번 앞 과제들의 선택 결과에서 다시 만든다.
        shutil.rmtree(adapter.base_harness())
        shutil.copytree(current, adapter.base_harness())
        lib.retain(args.tasks[:i])
        r = run_task(
            task, args.k, adapter=adapter, prop=prop, runs_root=adapter.spec.runs_root,
            modes=(mode,), libraries={mode: lib},
        )
        print(f"[{i + 1}/{len(args.tasks)}] {r.status:<8} {task} "
              f"{'; '.join(r.errors) if r.errors else ''}", flush=True)
        if r.status not in ("ok", "skipped"):
            return 1
        current = chosen_harness(adapter.spec.runs_root, task, mode) or current
        print(f"    다음 출발 harness: {current}", flush=True)
    shutil.rmtree(root / "final-harness", ignore_errors=True)
    shutil.copytree(current, root / "final-harness")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
