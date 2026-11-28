"""Harness² ↔ 줄인 AutoResearchClaw 연결.

ArcAdapter: 과제 1개 실행 = refine-only.sh 1회(12–13단계). harness 폴더는 13단계 Codex의 작업 폴더에 설치된다.
CodexProposer: Harness²의 harness 수정·선택·경험 정리 세션을 `codex exec`로 돌린다.
"""

from __future__ import annotations

import dataclasses
import fcntl
import json
import os
import re
import subprocess
import time
from pathlib import Path

import yaml

from harness2 import config
from harness2.core import prompts as h2prompts
from harness2.core import tree
from harness2.core.proposer import Proposer
from harness2.core.spec import BenchPrompts, BenchSpec, ChannelSpec
from harness2.substrate.codex import CodexSubstrate

ARC_RUNS = Path(__file__).resolve().parent.parent
CODEX_HOME = str(Path.home() / ".codex-agi")
PACE_DIR = Path(os.environ.get("ACPX_STATE_DIR", f"/tmp/acpx-paced-{os.environ['USER']}"))
MIN_GAP = int(os.environ.get("ACPX_MIN_GAP", "20"))


def _pace() -> None:
    """acpx-paced.sh와 같은 잠금·간격을 쓴다: Codex 호출을 짧은 간격으로 띄우면 429가 난다."""
    PACE_DIR.mkdir(parents=True, exist_ok=True)
    with open(PACE_DIR / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        last = PACE_DIR / "last"
        prev = int(last.read_text().strip() or 0) if last.exists() else 0
        time.sleep(max(0, MIN_GAP - (int(time.time()) - prev)))
        last.write_text(f"{int(time.time())}\n")


class CodexProposer(Proposer):
    """Proposer의 세션 실행만 Codex CLI로 바꾼다. 캐시·재시도·감사 기록·harvest는 부모 것."""

    def _opencode(self, cwd: Path, mission: str, system: str, wall: int) -> tuple[str, float, str]:
        (cwd / "MISSION.md").write_text(
            (f"{system}\n\n---\n\n" if system else "") + mission, encoding="utf-8"
        )
        (cwd / "output").mkdir(exist_ok=True)
        answer = cwd / "output" / "answer.md"
        prompt = (
            "Read MISSION.md first. Do what it asks. Reply with the requested output as "
            "your final message."
        )
        cmd = [
            "codex", "exec", "--skip-git-repo-check", "--sandbox", "workspace-write",
            "-C", str(cwd), "-o", str(answer), prompt,
        ]
        for attempt in range(4):
            _pace()
            p = subprocess.run(
                cmd, cwd=cwd, env={**config.scrub_env(), "CODEX_HOME": CODEX_HOME}, text=True,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=wall,
            )
            if "429 Too Many Requests" not in (p.stdout + p.stderr):
                break
            time.sleep(300)
        text = answer.read_text(errors="replace") if answer.is_file() else ""
        if text.strip():
            return text, 0.0, ""
        return "", 0.0, f"rc={p.returncode}: {(p.stderr or p.stdout)[-300:] or 'empty reply'}"


# 경험 정리 프롬프트에만 붙는 규칙. Harness² 원본은 실행 1회짜리 차이를 전부 confounded로 보고 거절하는데,
# 우리 실행은 편차가 커서 library가 항상 비었다. 같은 harness의 반복 실행이 base와 안 겹칠 때만 근거로 인정한다.
REPEAT_RULE = """\
# REPEATED RUNS OF ONE EDIT

Candidates whose harness trees are byte-identical are repeated runs of the same edit, not separate
edits. Files that every candidate and the base share (for example the placeholder README.md files)
are not edits; write no row for them. For a group of at least three identical-harness rollouts,
compare the group with the base rollouts (`context/rollouts/base*.md`) on the task's primary metric
and on whether each rewrite produced a result at all. If the two ranges do not overlap -- every
rollout of the group is better than every base rollout, or the group never shows a failure that
most base rollouts show -- that is an isolated execution contrast: give the row `helped` (or `hurt`
for the reverse), and a lesson may rest on it with confidence `medium`. If the ranges overlap, or
the group has fewer than three rollouts, the rules above stand unchanged."""

_orig_experience = h2prompts.experience
h2prompts.experience = lambda bp: _orig_experience(bp).replace(
    "# WHAT YOU DO NOT HAVE", REPEAT_RULE + "\n\n# WHAT YOU DO NOT HAVE", 1
)


# 13단계의 Codex는 작업 폴더(harness가 설치된 곳)에서 파일과 명령을 쓰는 agent다 (llm.acp.tools: true).
WORKER = """\
HOW THE AGENT RUNS HERE. An automated pipeline calls the coding agent once per rewrite request, a
few requests per run, all in one session. The agent's working directory is where this harness is
installed, so it can read skills and run scripts there with its shell tool; no GPU is visible to
it. It must not train models itself: the pipeline runs the code the agent returns and measures
it. Only the agent's FINAL message is collected, and it must contain the complete files as text.
Hooks (.codex/) do not fire and sub-agents (sub_agents/) cannot be installed in this runtime:
write neither. AGENTS.md, skills and scripts work.

THIS HARNESS IS CARRIED TO OTHER TASKS UNCHANGED: a different dataset, a different target metric,
even a different kind of model. Write how to work -- how to read earlier results, choose the next
change, check the returned code -- never the model, settings or numbers that happened to work on
this task; those are useless or harmful on the next one."""

# 사전 확인(probe-v3) 결과: skill 읽기와 script 실행은 동작, hook은 acpx 경유 Codex에서 발동하지 않음.
# sub-agent는 Codex 설정에 등록하는 설치 단계가 우리 실행 경로에 없다. 둘은 닫는다.
CLOSED = ("sub_agents/", ".codex/")


class _Substrate(CodexSubstrate):
    def surface(self):
        sf = super().surface()
        return dataclasses.replace(sf, stubs=tuple(x for x in sf.stubs if not x[0].startswith(CLOSED)))


def agent_actions(cwd: Path, trunc: int) -> str:
    """13단계 Codex 세션 기록에서 요청별 도구 호출과 출력을 뽑는다 (Harness²의 render_events는 이 형식을 안 읽는다)."""
    out: list[str] = []
    for f in sorted((Path(CODEX_HOME) / "sessions").rglob("rollout-*.jsonl")):
        text = f.read_text(errors="replace")
        if str(cwd) not in text[:20000]:
            continue
        turn = 0
        for line in text.splitlines():
            try:
                p = json.loads(line).get("payload") or {}
            except ValueError:
                continue
            kind = p.get("type")
            if kind == "task_started":
                turn += 1
                out.append(f"--- agent turn {turn} ---")
            elif kind == "custom_tool_call":
                out.append(f"[ACTION] {str(p.get('input'))[:trunc]}")
            elif kind == "custom_tool_call_output":
                o = p.get("output")
                o = "".join(x.get("text", "") for x in o) if isinstance(o, list) else str(o)
                out.append(f"[OBSERVATION] {o[:trunc]}")
    return "\n".join(out)


class ArcAdapter:
    def __init__(self, root: Path, tasks: list[str]):
        self.root = Path(root)
        self._tasks = list(tasks)
        self.substrate = _Substrate()
        channel = ChannelSpec("opencode", "codex-cli/gpt-6.1-terra")  # 종류 이름만 빌림: 실제 호출은 CodexProposer
        self.spec = BenchSpec(
            name="arc",
            runs_root=self.root / "runs",
            install_mode="codex_root",
            prompts=BenchPrompts(
                work="improve a small neural-network training script under fixed task rules",
                inv_levers=WORKER, dom_levers=WORKER,
            ),
            channels={"proposer": channel, "selector": channel},
        )
        # h0: AutoResearchClaw 13단계의 원래 지시문. base: 지금 과제의 출발 harness (run.py가 과제마다 갈아 끼운다).
        h0 = tree.read_tree(self.substrate.surface(), Path(__file__).parent / "h0")
        tree.write_tree(self.substrate.surface(), h0, self.root / "h0")
        if not self.base_harness().exists():
            tree.write_tree(self.substrate.surface(), h0, self.base_harness())

    # --- 과제 ---
    def tasks(self, split: str = "all") -> list[str]:
        return list(self._tasks)

    def domain_of(self, task_id: str) -> str:
        return "training"  # 한 도메인: Harness² library는 도메인별이라, 나누면 이미지 과제의 경험이 Shakespeare로 안 넘어간다

    def task_prompt(self, task_id: str) -> str:
        cfg = yaml.safe_load((ARC_RUNS / task_id / "config.arc.yaml").read_text())
        user = yaml.safe_load((ARC_RUNS / task_id / "prompts.refine.yaml").read_text())[
            "sub_prompts"]["iterative_improve"]["user"]
        rules = user.split("Current project files:")[0].replace("@AGI_ROOT@", str(ARC_RUNS.parent))
        fill = {
            "metric_key": cfg["experiment"]["metric_key"],
            "metric_direction": cfg["experiment"]["metric_direction"],
            "topic": cfg["research"]["topic"],
            "exp_plan_anchor": "", "condition_coverage_hint": "",
        }
        rules = re.sub(r"\{(\w+)\}", lambda m: str(fill.get(m.group(1), m.group(0))), rules)
        return (
            "An automated loop gets the starting code in main.py and model.py, asks a coding "
            f"agent to rewrite it up to {cfg['experiment']['max_iterations']} times, runs each "
            "version once and keeps the best. Each request to the agent reads:\n\n" + rules
        )

    def task_files(self, task_id: str) -> Path:
        # 출발 코드의 @AGI_ROOT@ 자리를 채운 사본 (refine-only.sh가 실행에 쓰는 것과 같은 내용)
        dst = self.root / "seeds" / task_id
        if not dst.exists():
            dst.mkdir(parents=True)
            for f in (ARC_RUNS / task_id / "seed").glob("*.py"):
                (dst / f.name).write_text(f.read_text().replace("@AGI_ROOT@", str(ARC_RUNS.parent)))
        return dst

    # --- harness ---
    def base_harness(self) -> Path:
        return self.root / "base"

    def validate_tree(self, harness: tree.Tree) -> None:
        bad = sorted(f for f in harness if f.startswith(CLOSED) and not f.endswith("README.md"))
        if bad:
            raise ValueError(f"Remove {', '.join(bad)}: this runtime cannot install it.")

    # --- 실행 ---
    def execute(
        self, task_id: str, harness_dir: Path | None, run_id: str, *, timeout: int | None = None
    ) -> Path:
        # H2ARC_TAG: 재실행이 옛 실행 폴더를 재사용하지 않게 한다.
        tag = os.environ.get("H2ARC_TAG", "")
        name = "h2-" + tag + re.sub(r"[^A-Za-z0-9_.-]+", "-", run_id)
        run_dir = ARC_RUNS / task_id / "artifacts" / name
        if self.delivered(run_dir):
            return run_dir
        if run_dir.exists():  # 중간에 죽은 실행: refine-only.sh는 있는 폴더를 거부한다
            run_dir.rename(run_dir.with_name(f"{name}.dead-{int(time.time())}"))
        subprocess.run(
            [str(ARC_RUNS / "refine-only.sh"), task_id, name, str(harness_dir or self.base_harness())],
            check=True, timeout=timeout, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        return run_dir

    def delivered(self, run_dir: Path) -> bool:
        return (Path(run_dir) / "stage-13" / "experiment_final" / "main.py").is_file()

    def _log(self, run_dir: Path) -> dict:
        return json.loads((Path(run_dir) / "stage-13" / "refinement_log.json").read_text())

    def trajectory(self, run_dir: Path, *, obs_trunc: int) -> str:
        run_dir = Path(run_dir)
        first = json.loads((run_dir / "stage-12" / "runs" / "run-1.json").read_text())
        log = self._log(run_dir)
        key = log["metric_key"]
        out = [
            "[ACTION] Run the starting code once",
            f"[OBSERVATION]\nmetrics: {first.get('metrics')}\n{(first.get('stdout') or '')[-1500:]}",
        ]
        prev = {p.name: p.read_text() for p in (run_dir / "stage-10" / "experiment").glob("*.py")}
        for it in log["iterations"]:
            vdir = run_dir / "stage-13" / it["version_dir"]
            cur = {p.name: p.read_text() for p in vdir.glob("*.py")}
            changed = sorted(n for n in cur if cur[n] != prev.get(n))
            out.append(
                f"[ACTION] Rewrite {it['iteration']}: the coding agent returned new "
                f"{', '.join(changed) or '(nothing changed)'}; run it once\n"
                + "\n\n".join(f"--- {n} ---\n{cur[n]}" for n in changed)[: obs_trunc // 4]
            )
            sb = it.get("sandbox_after_fix") or it.get("sandbox") or {}
            if isinstance(sb, str):
                sb = {}
            obs = (
                f"{key}: {it.get('metric')} ({'kept as best' if it.get('improved') else 'not kept'})\n"
                f"metrics: {sb.get('metrics')}\nelapsed_sec: {sb.get('elapsed_sec')}\n"
                f"{(sb.get('stdout') or '')[-1500:]}"
            )
            if sb.get("stderr"):
                out.append(f"[ERROR]\n{sb['stderr'][-1500:]}")
            out.append(f"[OBSERVATION]\n{obs}")
            if it.get("improved"):
                prev = cur
        out.append(f"[OBSERVATION]\nstopped: {log.get('stop_reason')}; best {key}: {log.get('best_metric')} from {log.get('best_version')}")
        acts = agent_actions(run_dir / "codex-cwd", 1200)
        out.append(
            "\n# What the coding agent did with its tools in this run, turn by turn (the first turns are session set-up; the later ones are the rewrite and fix requests, in order)\n"
            + (acts or "(no tool calls recorded)")
        )
        return "\n".join(out)

    def deliverable_files(self, run_dir: Path) -> dict[str, str]:
        log = self._log(run_dir)
        files = {
            "result.txt": (
                f"best {log['metric_key']} ({log['metric_direction']}): {log.get('best_metric')}\n"
                f"starting code {log['metric_key']}: {log.get('baseline_metric')}\n"
            )
        }
        for p in sorted((Path(run_dir) / "stage-13" / "experiment_final").glob("*.py")):
            files[p.name] = p.read_text()
        return files

    def deliverable_text(self, run_dir: Path) -> str:
        return "\n\n".join(f"--- {n} ---\n{t}" for n, t in self.deliverable_files(run_dir).items())

    def best_metric(self, run_dir: Path) -> float | None:
        return self._log(run_dir).get("best_metric")
