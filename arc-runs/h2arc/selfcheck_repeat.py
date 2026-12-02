import json, os, sys, tempfile
from pathlib import Path
os.environ["H2ARC_REPEATS"] = "3"
sys.path.insert(0, sys.argv[1])
import adapter as A
from harness2.core.spec import RunView
assert A.ArcAdapter is A.RepeatAdapter and A.h2sel.run_selection is A._mean_selection
tmp = Path(tempfile.mkdtemp())
ad = A.ArcAdapter(tmp / "root", ["cifar10-acc"])
def fake(self, task_id, hdir, run_id, timeout=None):
    d = tmp / "art" / ("h2-" + run_id.replace("/", "-")); (d / "stage-13" / "experiment_final").mkdir(parents=True, exist_ok=True)
    v = {"r1": 0.70, "r2": 0.80, "r3": 0.75}[run_id[-2:]] + (0.1 if "c2" in run_id else 0)
    (d / "stage-13" / "refinement_log.json").write_text(json.dumps({"metric_key": "val_acc", "metric_direction": "maximize", "best_metric": v, "baseline_metric": 0.5}))
    (d / "stage-13" / "experiment_final" / "main.py").write_text(f"# {v}\n")
    return d
A._BaseAdapter.execute = fake
runs = {}
for lbl in ("c1", "c2", "c3"):
    rd = ad.execute("cifar10-acc", tmp, f"ns/cifar10-acc/{lbl}")
    assert rd.name == f"h2-ns-cifar10-acc-{lbl}", rd
    runs[lbl] = RunView(label=lbl, run_id=lbl, run_dir=rd, ok=True, delivered=ad.delivered(rd))
assert abs(ad.best_metric(runs["c1"].run_dir) - 0.75) < 1e-9
assert "0.9" in ad.deliverable_files(runs["c2"].run_dir)["main.py"]
sel = A.h2sel.run_selection("cifar10-acc", 3, "seq", runs, adapter=ad, prop=None, work_dir=tmp / "w", pool_kind="finals")
assert sel.ok and sel.chosen_label == "c2", sel
print("selfcheck ok:", sel.why)
