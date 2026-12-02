# 12/1: harness가 왜 점수를 못 올리는지 보려고, 실행별 수정 곡선을 모은다. 사용: analyze.py <arc-runs> > out.json
import json, glob, sys, re
root = sys.argv[1]
out = []
pats = ["*/artifacts/h2-jmed4-*", "*/artifacts/h2-jmed5-*", "*/artifacts/mt-t62solmed-joint4-*", "*/artifacts/mt-t62solmed-it5-joint-*"]
for p in pats:
    for d in sorted(glob.glob(f"{root}/{p}")):
        if d.endswith(".failed-gres"):
            continue
        f = d + "/stage-13/refinement_log.json"
        try:
            L = json.load(open(f))
        except Exception:
            out.append({"run": d.split("/")[-1], "task": d.split("/")[-3], "missing": True}); continue
        its = []
        for it in L.get("iterations", []) if isinstance(L.get("iterations"), list) else []:
            sb = it.get("sandbox") or {}
            its.append({"m": it.get("metric"), "rc": sb.get("returncode"), "sec": sb.get("elapsed_sec"),
                        "to": sb.get("timed_out"), "err": (sb.get("stderr") or "")[-200:]})
        out.append({"run": d.split("/")[-1], "task": d.split("/")[-3], "dir": L.get("metric_direction"),
                    "base": L.get("baseline_metric"), "best": L.get("best_metric"), "bestv": L.get("best_version"), "its": its})
json.dump(out, sys.stdout)
