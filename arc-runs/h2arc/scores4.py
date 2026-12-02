import json, glob, os, re, statistics as st, sys
root = sys.argv[1]; tag = sys.argv[2]
rows = {}
for f in glob.glob(f"{root}/cifar10-*/artifacts/h2-{tag}-arc-cx-*-joint-*/stage-13/refinement_log.json"):
    m = re.search(r"-joint-(\w+?)-(cifar10-\w+)-r(\d)", f)
    if not m: continue
    cand, task, r = m.groups()
    try: d = json.load(open(f))
    except Exception: continue
    if d.get("best_metric") is None: continue
    rows.setdefault(cand, {}).setdefault(task, []).append(d["best_metric"])
for c in sorted(rows):
    print(c, {t: (round(st.mean(v), 4), len(v)) for t, v in sorted(rows[c].items())})
