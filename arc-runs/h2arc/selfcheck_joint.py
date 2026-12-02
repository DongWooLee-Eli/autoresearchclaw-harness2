"""JointAdapter 점수 계산 self-check. 가짜 실행 폴더로 기준 표준화 점수와 방향을 확인한다.
사용(lecun/turing-1): H2ARC_JOINT=cifar10-acc,cifar10-params H2ARC_REPEATS=3 H2ARC_TAG=t- PYTHONPATH=../harness2 python3.12 h2arc/selfcheck_joint.py"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter as A  # noqa: E402

tmp = Path(tempfile.mkdtemp())


def run(name, metric):
    d = tmp / name
    (d / "stage-13" / "experiment_final").mkdir(parents=True)
    (d / "stage-13" / "experiment_final" / "main.py").write_text("x")
    (d / "stage-13" / "refinement_log.json").write_text(json.dumps({"best_metric": metric, "metric_key": "m", "metric_direction": "maximize"}))
    return str(d)


def agg(name, acc, params):
    d = tmp / "joint" / name
    d.mkdir(parents=True)
    (d / "joint.json").write_text(json.dumps({
        "cifar10-acc": [run(f"{name}-a{i}", v) for i, v in enumerate(acc)],
        "cifar10-params": [run(f"{name}-p{i}", v) for i, v in enumerate(params)]}))
    return d


ad = object.__new__(A.JointAdapter)
agg("h2-t-arc-cx-agg3-joint-base1", [0.78], [4000])
agg("h2-t-arc-cx-agg3-joint-base2", [0.80], [6000])
b3 = agg("h2-t-arc-cx-agg3-joint-base3", [0.82], [5000])
same = agg("h2-t-arc-cx-seq3-joint-c1", [0.80, 0.80, 0.80], [5000, 5000, 5000])
better = agg("h2-t-arc-cx-seq3-joint-c2", [0.82, 0.82, 0.82], [4000, 4000, 4000])
worse = agg("h2-t-arc-cx-seq3-joint-c3", [0.78, 0.78, 0.78], [6000, 6000, 6000])
assert abs(ad.best_metric(same)) < 1e-9, ad.best_metric(same)
assert abs(ad.best_metric(better) - 1.0) < 1e-9, ad.best_metric(better)  # acc +1sd, params -1sd(=좋아짐) → 평균 +1
assert abs(ad.best_metric(worse) + 1.0) < 1e-9, ad.best_metric(worse)
assert abs(ad.best_metric(b3) - 0.5) < 1e-9  # 기준 실행 하나도 같은 식: acc +1sd, params 0 → 0.5
assert A._direction("joint") == "maximize" and A._direction("cifar10-params") == "minimize"
assert A.ArcAdapter is A.JointAdapter
print("ok", ad.best_metric(same), ad.best_metric(better), ad.best_metric(worse))
print(ad.deliverable_files(better)["result.txt"])
