# 12/1: H2ARC_RESEARCH=1일 때 harness 수정 prompt 세 곳이 바뀌고, 끄면 원래 그대로인지 확인한다. 사용: H2ARC_RESEARCH=0|1 python3 h2arc/selfcheck_research.py
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import adapter as A
from harness2.core import prompts as P
from harness2.core.spec import BenchPrompts
bp = BenchPrompts(work="improve a small neural-network training script under fixed task rules", inv_levers=A.WORKER, dom_levers=A.WORKER)
on = os.environ.get("H2ARC_RESEARCH") == "1"
txt = {"inv": P.propose(bp, "INV", "codex", round_t=1), "dom": P.propose(bp, "DOM", "codex", round_t=1), "comp": P.compose_round(bp, "codex", t=1, k=6)}
new = ["WRITE HOW TO DO RESEARCH", "a CONTRAST", "WHERE TO PUT IT", "each rewrite's measured result", "find what\nlimits the result"]
old = ["WRITE THE FACT ITSELF", "a DIVERGENCE", "ALWAYS-ON PROSE IS THE EXPENSIVE OPTION", "score anywhere in your", "fix its\nearliest observed divergence"]
for i, (n, o) in enumerate(zip(new, old)):
    t = txt["inv"] if i != 4 else txt["inv"]
    assert (n in t) == on and (o in t) != on, (n, o, on)
assert ("WHERE TO PUT IT" in txt["comp"]) == on and ("each rewrite's measured result" in txt["comp"]) == on
assert ("a CONTRAST" in txt["dom"]) == on and ("WRITE HOW TO DO RESEARCH" in txt["dom"]) == on
print("research" if on else "original", "ok", {k: len(v) for k, v in txt.items()})
