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
        if os.environ.get("H2ARC_EFFORT"):  # 없으면 terra 기본값(low)으로 돈다
            cmd[2:2] = ["-c", f"model_reasoning_effort={os.environ['H2ARC_EFFORT']}"]
        if os.environ.get("H2ARC_MODEL"):  # 11/30 민규: 없으면 ~/.codex-agi/config.toml의 model(gpt-6.1-terra)
            cmd[2:2] = ["-c", f"model={os.environ['H2ARC_MODEL']}"]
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


# 12/1 민규 "실패만 고치는거는 안되고 개선이 되게 해야하고", "글을 더하는거도 시켜야하고": harness 수정 prompt 세 곳을 연구용으로 바꾼다.
# (1) 실패 고치기 → 점수 차이에서 개선 찾기 (2) 과제 사실 적기 → 다른 과제로 옮겨 가는 연구 방법 적기 (3) AGENTS.md 글 더하기 허용.
# 켜기: H2ARC_RESEARCH=1. 끄면 원래 prompt 그대로다.
RESEARCH = os.environ.get("H2ARC_RESEARCH") == "1"

RESEARCH_HOW = """\
# HOW TO DECIDE WHAT TO CHANGE

Every edit must trace to evidence in the rollouts. Each rollout shows the measured result after
every rewrite. Most runs here finish without errors, so the main evidence is not failure but the
result: which runs ended higher, and what their agent did differently -- how it read earlier
results, how large its changes were, when it tried a new direction instead of tuning a number,
how it used the run budget. Prefer, in order:
  1. a CONTRAST -- higher-scoring rollouts worked differently from lower-scoring ones. Write that
     way of working as a rule.
  2. UNUSED ROOM -- every run left the same kind of improvement untried. Write a rule that makes
     the agent try it.
  3. a repeated concrete failure -- the same error or omission in every run.
A harness that only prevents failures cannot raise the result when runs rarely fail. Do not
restate what the harness already says clearly; duplicated instruction dilutes the rest."""

RESEARCH_GENERALIZE = """\
# WRITE HOW TO DO RESEARCH, NOT WHAT WORKED HERE

The harness is carried unchanged to other training tasks: a different dataset, a different target
metric, even a different kind of model. Facts about this task -- an architecture, a parameter
count, a learning rate, any setting or number that happened to work -- are useless or harmful
there. Do not write them. Write the research procedure that made the better runs better, so that
it would change what the agent does on a task it has never seen.

  task fact        "a 10-channel stem with two depthwise blocks reached 52.7% at 1,304
                    parameters"                              -- do not write
  research rule    "before each rewrite, list which earlier rewrites raised the result and what
                    they changed, then pick the next change from that list"
  too generic      "be thorough"                             -- changes no behaviour

`context/library/` holds finished harnesses from earlier tasks. They are examples to learn from,
not files on disk where your harness runs; copy a component into `context/harness/` to use it."""

RESEARCH_WHERE = """\
WHERE TO PUT IT. A rule about how the agent does research applies to every rewrite, so it belongs
in `AGENTS.md`, which is read on every turn; a skill is opened only when its trigger fires. Add
such rules to `AGENTS.md` -- it has room (cap 8,000 characters). Use a SKILL for a procedure with
a clear trigger, and a SCRIPT for a deterministic check the runs did by hand.

"""

_ANSWER_OLD = ("There is no rubric, grading criteria, answer key, reference solution or score anywhere in your\n"
               "context, and nothing in it should be treated as one.")
_ANSWER_NEW = ("There is no rubric, answer key or reference solution in your context. The rollouts do show\n"
               "each rewrite's measured result: that is the task's own target, and the evidence to use.")
_INV_OLD = ("Trace the workflow, fix its\nearliest observed divergence, and match each failure to the cheapest effective component:")
_INV_NEW = ("Trace the workflow, find what\nlimits the result -- a failure, or a working run that left improvement untried -- and match it\nto the cheapest effective component:")
_WHERE_RX = re.compile(r"ALWAYS-ON PROSE IS THE EXPENSIVE OPTION\..*?(?=A skill only exists if the agent knows)", re.S)
_HOW_RX = re.compile(r"# HOW TO DECIDE WHAT TO CHANGE\n.*?duplicated instruction dilutes the rest\.", re.S)


def _research(text: str) -> str:
    """원래 prompt 문장을 연구용으로 바꾼다. 바꿀 문장이 없으면 그대로 둔다(compose·aggregate에는 INV·HOW가 없다)."""
    text = text.replace(_ANSWER_OLD, _ANSWER_NEW).replace(_INV_OLD, _INV_NEW)
    text = _WHERE_RX.sub(lambda m: RESEARCH_WHERE, text)
    return _HOW_RX.sub(lambda m: RESEARCH_HOW, text)


if RESEARCH:
    h2prompts.GENERALIZE = RESEARCH_GENERALIZE
    for _name in ("propose", "compose_round", "aggregate"):
        _f = getattr(h2prompts, _name)
        setattr(h2prompts, _name, lambda *a, _f=_f, **kw: _research(_f(*a, **kw)))


# 12/1 21시 민규 "근거를 잡을 수 있는거로 해라. 그거는 harness2의 세팅이고 우리는 ... research process의 개선이니까",
# "안해본 것도 시도해볼 줄 알아야할 것 같아. 지금은 그냥 실패만 고치는거라서": 네 곳을 더 바꾼다.
# (1) INV 부품 목록에 연구 과정 항목 (2) "judgment를 자동화하지 말라" 삭제
# (3) 근거 요구를 실패 수정(순간)과 과정 변경(실행 전체의 모양 + 가설)으로 나눔 (4) KEEP_BASE는 점수로만 고름.
# 켜기: H2ARC_EXPLORE=1 (H2ARC_RESEARCH=1 위에 얹는다). 끄면 위 연구용 prompt 그대로다.
EXPLORE = os.environ.get("H2ARC_EXPLORE") == "1"

_EXPLORE_SUBS = [
    # (1) INV 첫 문단: 실패·남은 개선 외에 새 방향을 못 내는 연구 과정도 고칠 대상, "가장 싼 부품" 대신 맞는 부품
    (_INV_NEW,
     "Trace the workflow, find what\nlimits the result -- a failure, a working run that left improvement untried, or a research\n"
     "process that never produces a new direction -- and change it with the component that fits:"),
    # (2)+(1) 목록 마지막 줄: judgment 자동화 금지를 빼고 RESEARCH PROCESS 항목을 더함
    ("- ORDINARY SEQUENCING: prefer concise always-on guidance. Do not add code for a one-off mistake\n"
     "  or automate professional judgment.",
     "- ORDINARY SEQUENCING: prefer concise always-on guidance. Do not add code for a one-off mistake.\n"
     "- RESEARCH PROCESS: how the agent generates, judges and tests ideas. For example: write several\n"
     "  substantively different hypotheses before a rewrite and critique them before choosing; review\n"
     "  the returned code and the reasoning behind it before finishing; keep a ledger of directions\n"
     "  already tried and what they scored; reserve part of the rewrite budget for untried directions\n"
     "  instead of only tuning the current best. Such a process is research judgment made explicit --\n"
     "  write it in `AGENTS.md`, or as a skill named there."),
    # (3) 근거 요구: 연구용 HOW의 첫 문장
    ("Every edit must trace to evidence in the rollouts. Each rollout shows the measured result after\n"
     "every rewrite.",
     "Ground every edit in the rollouts, but evidence comes in two kinds. A fix for a failure cites the\n"
     "moment it happened. A change to the research process cites a pattern across whole runs -- the\n"
     "result stopped improving, changes shrank to numeric tweaks, no rewrite tried a new direction, ideas\n"
     "were never compared or reviewed -- and states the hypothesis it tests: what the agent will do\n"
     "differently and why that should raise the result. Each candidate is itself an experiment: it is\n"
     "run and measured before anything is kept, so a process the runs never tried is not speculation;\n"
     "it is the test this round exists to run. Each rollout shows the measured result after\n"
     "every rewrite."),
    # (3) 같은 목록에 4번째 항목
    ("  3. a repeated concrete failure -- the same error or omission in every run.\n",
     "  3. an UNTRIED PROCESS -- every run worked the same way (same kind of changes, no new direction,\n"
     "     no comparison of ideas) and the result stalled. Write a research process that changes it.\n"
     "  4. a repeated concrete failure -- the same error or omission in every run.\n"),
    # (3) 형태 문단 첫 문장
    ("Change only what a trajectory shows needs changing -- but WHERE",
     "Change what the evidence above argues for, including a process the runs never tried -- but WHERE"),
    # (3) 가장 방어하기 쉬운 하나 → 점수를 가장 올릴 하나
    ("Do not hedge toward an average or try to cover every base -- commit to the single most defensible version of your dimension.",
     "Do not hedge toward an average or try to cover every base -- commit to the single version of your dimension most likely to raise the result, even if it is a larger change than a failure fix."),
    # (3) 증거 문단 끝 문장 (context.mission)
    ("Cite the specific trajectory moment behind every change; one you cannot trace to a moment is speculation.",
     "Cite the evidence behind every change: the moment for a failure fix; the run-wide pattern and the hypothesis it tests for a process change."),
    # (4) 후보 제안의 KEEP_BASE 안내
    ("- If the evidence does not argue for any change, leave everything as it is and say KEEP_BASE\n"
     "  in your notes. That is a real answer, not a failure: adaptation the evidence does not support\n"
     "  costs context and buys nothing.",
     "- If you find nothing worth testing -- no failure, no unused room, no process worth trying --\n"
     "  leave everything as it is and say KEEP_BASE in your notes with that reason. An unchanged\n"
     "  harness tests nothing, so prefer a change you can state a hypothesis for."),
    # (4) 합치기·마지막 합치기의 KEEP_BASE 설명
    ("KEEP_BASE is a real answer, not a failure. Adaptation that the evidence does not argue for is a\n"
     "regression: it costs context and buys nothing.",
     "Decide by the measured results. If a candidate's rollouts scored better than the current\n"
     "checkpoint's, adopt or merge it. Choose KEEP_BASE only when no candidate scored better, and say\n"
     "in your notes what the candidates' results showed."),
]


def _explore(text: str) -> str:
    """연구용 prompt에 위 네 곳을 더 바꾼다. 그 단계 prompt에 없는 문장은 건너뛴다."""
    for old, new in _EXPLORE_SUBS:
        text = text.replace(old, new)
    return text


if EXPLORE:
    from harness2.core import context as h2context
    for _name in ("propose", "compose_round", "aggregate"):
        _f = getattr(h2prompts, _name)
        setattr(h2prompts, _name, lambda *a, _f=_f, **kw: _explore(_f(*a, **kw)))
    _orig_mission = h2context.mission
    h2context.mission = lambda *a, **kw: _explore(_orig_mission(*a, **kw))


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

# 11/29 민규: harness가 점수에 영향을 줄 여지를 키운다. 수정 기록에서 agent는 처음 몇 번만 크게 고치고 이후엔 숫자만 만지며 점수가 멈췄다.
# 켜면 harness 수정 쪽에 (1) 목표가 점수라는 것과 정체 신호를 알리고 (2) 수정마다 바뀐 줄 수·점수 표를 보여 준다.
PLATEAU = os.environ.get("H2ARC_PLATEAU") == "1"
if PLATEAU:
    WORKER += """

THE GOAL IS THE TASK TARGET. Judge every edit by whether it would improve the target quantity the
task asks to improve, not by whether it makes the agent's experiments tidier or easier to attribute. Each
rollout opens with a per-rewrite table (lines changed, result, best so far). A common failure is a
PLATEAU: after a few early rewrites the agent only nudges numeric settings, lines changed shrink,
and the best result stops moving while rewrites remain. When the table shows this, the earliest
divergence is the agent's search procedure, and the cheapest effective fix is a procedure that
makes later rewrites explore: for example keeping a ledger of directions already tried, and
requiring a substantively different hypothesis (a different model family, training scheme, data
pipeline or objective allowed by the task rules) once small tweaks stop improving. Advice to make
changes smaller or isolate one factor at a time works against this and needs evidence that large
changes actually hurt the result."""

# 사전 확인(probe-v3) 결과: skill 읽기와 script 실행은 동작, hook은 acpx 경유 Codex에서 발동하지 않음.
# sub-agent는 Codex 설정에 등록하는 설치 단계가 우리 실행 경로에 없다. 둘은 닫는다.
CLOSED = ("sub_agents/", ".codex/")


class _Substrate(CodexSubstrate):
    def surface(self):
        sf = super().surface()
        return dataclasses.replace(sf, stubs=tuple(x for x in sf.stubs if not x[0].startswith(CLOSED)))


def _rewrite_table(run_dir: Path, log: dict) -> str:
    """수정마다 직전 판 대비 바뀐 줄 수, 점수, 그때까지 최고 점수."""
    import difflib
    prev = "".join(p.read_text() for p in sorted((run_dir / "stage-10" / "experiment").glob("*.py"))).splitlines()
    rows, best = ["# Per-rewrite summary (lines changed vs the previous rewrite)", "rewrite | lines changed | score | best so far"], None
    for it in log["iterations"]:
        cur = "".join(p.read_text() for p in sorted((run_dir / "stage-13" / it["version_dir"]).glob("*.py"))).splitlines()
        n = sum(1 for l in difflib.unified_diff(prev, cur, lineterm="") if l[:1] in "+-" and not l.startswith(("+++", "---")))
        m = it.get("metric")
        if m is not None and (best is None or it.get("improved")):
            best = m
        rows.append(f"{it['iteration']} | {n} | {m} | {best}")
        prev = cur
    return "\n".join(rows)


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
            f"agent to rewrite it up to {os.environ.get('ARC_MAX_ITERS') or cfg['experiment']['max_iterations']} times, runs each "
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
        out = [_rewrite_table(run_dir, log)] if PLATEAU else []
        out += [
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


# --- 후보 반복 실행 (H2ARC_REPEATS>1, 11/29 추가) ---
# 후보 harness 하나를 한 번만 돌리면 실행 간 흔들림(cifar10-acc 0.69–0.80)에 묻혀 고를 수 없다.
# 그래서 후보마다 REPEATS번 돌리고, 최종 후보(c1..ck)는 LLM 대신 평균 점수로 고른다. 기준(base) 실행은 그대로다.
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

from harness2.core import selection as h2sel  # noqa: E402

REPEATS = int(os.environ.get("H2ARC_REPEATS", "1"))


def _direction(task_id: str) -> str:
    return yaml.safe_load((ARC_RUNS / task_id / "config.arc.yaml").read_text())["experiment"]["metric_direction"]


_BaseAdapter = ArcAdapter  # 아래에서 ArcAdapter 이름을 RepeatAdapter로 바꾸므로 원래 클래스를 따로 잡아 둔다


class RepeatAdapter(_BaseAdapter):
    """후보 실행 1회 = refine-only.sh REPEATS회. 묶음 폴더의 repeats.json이 반복 실행 폴더들을 가리킨다."""

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        if harness_dir is None:  # 기준 실행
            return super().execute(task_id, harness_dir, run_id, timeout=timeout)
        with ThreadPoolExecutor(REPEATS) as pool:
            reps = list(pool.map(
                lambda i: _BaseAdapter.execute(self, task_id, harness_dir, f"{run_id}-r{i}", timeout=timeout),
                range(1, REPEATS + 1)))
        agg = reps[0].with_name(reps[0].name[: -len("-r1")])
        agg.mkdir(exist_ok=True)
        (agg / "repeats.json").write_text(json.dumps([str(r) for r in reps]))
        return agg

    def _reps(self, run_dir):
        f = Path(run_dir) / "repeats.json"
        return [Path(p) for p in json.loads(f.read_text())] if f.exists() else None

    def _vals(self, reps):
        return [_BaseAdapter.best_metric(self, r) for r in reps]

    def delivered(self, run_dir):
        reps = self._reps(run_dir)
        return all(_BaseAdapter.delivered(self, r) for r in reps) if reps else super().delivered(run_dir)

    def best_metric(self, run_dir):
        reps = self._reps(run_dir)
        if not reps:
            return super().best_metric(run_dir)
        vals = self._vals(reps)
        return None if None in vals else sum(vals) / len(vals)

    def trajectory(self, run_dir, *, obs_trunc):
        reps = self._reps(run_dir)
        if not reps:
            return super().trajectory(run_dir, obs_trunc=obs_trunc)
        return "\n\n".join(
            f"# Repeat {i} of {len(reps)}: the same harness, run again from the same starting code "
            f"(best {v})\n" + _BaseAdapter.trajectory(self, r, obs_trunc=obs_trunc)
            for i, (r, v) in enumerate(zip(reps, self._vals(reps)), 1))

    def deliverable_files(self, run_dir):
        reps = self._reps(run_dir)
        if not reps:
            return super().deliverable_files(run_dir)
        vals = self._vals(reps)
        log = self._log(reps[0])
        pick = max if log["metric_direction"] == "maximize" else min
        files = _BaseAdapter.deliverable_files(self, reps[vals.index(pick(vals))])  # 코드는 가장 좋은 반복의 것
        files["result.txt"] = (
            f"mean best {log['metric_key']} over {len(reps)} repeats ({log['metric_direction']}): "
            f"{self.best_metric(run_dir)}\nbest per repeat: {vals}\ncode below is from the best repeat\n"
            + files["result.txt"])
        return files


_llm_selection = h2sel.run_selection


def _mean_selection(task_id, k, mode, candidates, *, adapter, prop, work_dir, pool_kind="mixed"):
    if REPEATS <= 1 or pool_kind != "finals":
        return _llm_selection(task_id, k, mode, candidates, adapter=adapter, prop=prop,
                              work_dir=work_dir, pool_kind=pool_kind)
    sel = h2sel.Selection(task_id=task_id, mode=mode, k=k, evidence=f"mean of {REPEATS} repeats")
    sel.n_candidates = len(candidates)
    scores = {lbl: adapter.best_metric(rv.run_dir) if rv.delivered else None for lbl, rv in candidates.items()}
    valid = {lbl: s for lbl, s in scores.items() if s is not None}
    if not valid:
        sel.error = "no candidate produced a score"
        return sel
    best = (max if _direction(task_id) == "maximize" else min)(valid, key=valid.get)
    sel.id_map = {lbl: lbl for lbl in candidates}
    sel.chosen_id = sel.chosen_label = best
    sel.why = f"best mean score over {REPEATS} repeats: {scores}"
    sel.ok = True
    sel.chosen_run_id = candidates[best].run_id
    root = Path(work_dir) / "selection" / f"{mode}{k}"
    root.mkdir(parents=True, exist_ok=True)
    h2sel._persist(sel, root, str(candidates[best].run_dir))
    return sel


if REPEATS > 1:
    h2sel.run_selection = _mean_selection
    ArcAdapter = RepeatAdapter  # run.py가 가져가는 이름


# --- 과제 묶음 (H2ARC_JOINT, 11/30 민규) ---
# 민규님: "과제 3개를 같이 해야하지 않을까? meta learning도 그러지않나. harness 1개에서 3개 다 진행하고 모두 올리는 쪽으로"
# 과제 id "joint" 하나 = H2ARC_JOINT의 과제들. 실행 1회 = 과제마다 refine-only.sh(기준은 1번, 후보는 REPEATS번).
# 점수 = 과제마다 (후보 평균 - 기준 harness 평균) / 기준 harness 표준편차를 방향에 맞춰 구하고 과제끼리 평균한다.
# 과제마다 단위와 흔들림 크기가 달라(acc ±0.02, params ±50%) 그대로 평균하면 params가 점수를 정하기 때문이다.
import shutil  # noqa: E402

JOINT = [t for t in os.environ.get("H2ARC_JOINT", "").split(",") if t]
JOINT_ID = "joint"


class JointAdapter(RepeatAdapter):
    def task_prompt(self, task_id):
        if task_id != JOINT_ID:
            return super().task_prompt(task_id)
        parts = [f"## Task {i}: {t}\n\n" + super(JointAdapter, self).task_prompt(t) for i, t in enumerate(JOINT, 1)]
        return (
            f"The same harness is used, unchanged, on all {len(JOINT)} tasks below. Each run runs every task. "
            "A harness is scored on all of them together: for each task, how far its mean result moves from "
            "the starting harness's mean in units of the starting harness's run-to-run spread (better = positive), "
            "averaged over the tasks.\n\n" + "\n\n".join(parts)
        )

    def task_files(self, task_id):
        if task_id != JOINT_ID:
            return super().task_files(task_id)
        dst = self.root / "seeds" / JOINT_ID
        if not dst.exists():
            for t in JOINT:
                shutil.copytree(super().task_files(t), dst / t)
        return dst

    def execute(self, task_id, harness_dir, run_id, *, timeout=None):
        if task_id != JOINT_ID:
            return super().execute(task_id, harness_dir, run_id, timeout=timeout)
        n = 1 if harness_dir is None else REPEATS
        jobs = [(t, i) for t in JOINT for i in range(1, n + 1)]
        with ThreadPoolExecutor(len(jobs)) as pool:
            dirs = list(pool.map(
                lambda j: _BaseAdapter.execute(self, j[0], harness_dir, f"{run_id}-{j[0]}-r{j[1]}", timeout=timeout),
                jobs))
        agg = ARC_RUNS / "joint" / "artifacts" / ("h2-" + os.environ.get("H2ARC_TAG", "") + re.sub(r"[^A-Za-z0-9_.-]+", "-", run_id))
        agg.mkdir(parents=True, exist_ok=True)
        runs = {t: [str(d) for (tt, _), d in zip(jobs, dirs) if tt == t] for t in JOINT}
        (agg / "joint.json").write_text(json.dumps(runs))
        return agg

    def _joint(self, run_dir):
        f = Path(run_dir) / "joint.json"
        return {t: [Path(p) for p in ps] for t, ps in json.loads(f.read_text()).items()} if f.exists() else None

    def delivered(self, run_dir):
        runs = self._joint(run_dir)
        if runs is None:
            return super().delivered(run_dir)
        return all(_BaseAdapter.delivered(self, r) for rs in runs.values() for r in rs)

    def _task_means(self, run_dir):
        out = {}
        for t, rs in self._joint(run_dir).items():
            vals = [_BaseAdapter.best_metric(self, r) if _BaseAdapter.delivered(self, r) else None for r in rs]
            out[t] = None if None in vals or not vals else vals
        return out

    def _base_stats(self, run_dir):
        # 같은 과제 폴더의 기준 실행(…-base1, -base2, …) 묶음에서 과제별 평균과 표준편차를 구한다.
        # 기준 실행은 이름 공간이 후보와 달라(agg3 대 seq3) 태그와 "-joint-base"로만 찾는다.
        vals = {t: [] for t in JOINT}
        pat = "h2-" + os.environ.get("H2ARC_TAG", "") + f"*-{JOINT_ID}-base*"
        for b in sorted(Path(run_dir).parent.glob(pat)):
            if (b / "joint.json").exists():
                for t, v in self._task_means(b).items():
                    if v:
                        vals[t] += v
        stats = {}
        for t, v in vals.items():
            if len(v) < 2:
                return None
            m = sum(v) / len(v)
            sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5
            stats[t] = (m, sd if sd > 0 else abs(m) * 0.01 or 1.0)
        return stats

    def _task_scores(self, run_dir):
        stats, means = self._base_stats(run_dir), self._task_means(run_dir)
        if stats is None:
            return None, means
        sc = {}
        for t, v in means.items():
            if v is None:
                return None, means
            m, sd = stats[t]
            sign = 1 if _direction(t) == "maximize" else -1
            sc[t] = sign * (sum(v) / len(v) - m) / sd
        return sc, means

    def best_metric(self, run_dir):
        if self._joint(run_dir) is None:
            return super().best_metric(run_dir)
        sc, _ = self._task_scores(run_dir)
        return None if sc is None else sum(sc.values()) / len(sc)

    def trajectory(self, run_dir, *, obs_trunc):
        runs = self._joint(run_dir)
        if runs is None:
            return super().trajectory(run_dir, obs_trunc=obs_trunc)
        sc, means = self._task_scores(run_dir)
        out = [f"# Joint score (mean over tasks of standardized gain vs the starting harness): {self.best_metric(run_dir)}"]
        for t, rs in runs.items():
            out.append(f"\n# ===== Task {t}: results {means[t]}, standardized gain {None if sc is None else sc[t]} =====")
            for i, r in enumerate(rs, 1):
                out.append(f"\n## {t}, run {i} of {len(rs)}\n" + _BaseAdapter.trajectory(self, r, obs_trunc=obs_trunc))
        return "\n".join(out)

    def deliverable_files(self, run_dir):
        runs = self._joint(run_dir)
        if runs is None:
            if not (Path(run_dir) / "stage-13" / "refinement_log.json").is_file():
                return {"result.txt": "this run produced no result (it failed before writing one)\n"}
            return super().deliverable_files(run_dir)
        sc, means = self._task_scores(run_dir)
        files = {"result.txt": f"joint score: {self.best_metric(run_dir)}\nper task results: {means}\nper task standardized gain: {sc}\n"}
        for t, rs in runs.items():
            for n, txt in _BaseAdapter.deliverable_files(self, rs[0]).items():
                files[f"{t}/{n}"] = txt  # 코드는 과제마다 첫 반복의 것
        return files


_direction_task = _direction


def _direction(task_id):  # noqa: F811  joint 점수는 높을수록 좋다
    return "maximize" if task_id == JOINT_ID else _direction_task(task_id)


if JOINT:
    assert REPEATS > 1, "H2ARC_JOINT는 H2ARC_REPEATS>1과 함께 쓴다(최종 후보를 평균 점수로 고른다)"
    ArcAdapter = JointAdapter  # run.py가 가져가는 이름
