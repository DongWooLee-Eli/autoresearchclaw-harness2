import json, glob, re, sys
root, name = sys.argv[1], sys.argv[2]
for d in sorted(glob.glob(f"{root}/*/artifacts/mt-{name}-*")):
    f = d + "/stage-13/refinement_log.json"
    try:
        L = json.load(open(f)); v = (L.get("best_metric"), L.get("baseline_metric"), L.get("iterations"))
    except Exception as e:
        v = ("없음", type(e).__name__)
    print(d.split("/")[-3], d.split("/")[-1], v)
