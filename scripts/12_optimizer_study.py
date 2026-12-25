import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from sklearn.metrics import f1_score
from ham10000.phase2 import full_metrics, phase2_data
from ham10000.tuning import OPTIMISERS, SPACES, CVObjective, build, decode, optimise

D = {}


def run(job):
    """One search. Every evaluated point is stored, not only the best one.

    'GWO mirrored' searches the same space with every axis flipped (u -> 1 - u): an optimiser without a preference for the origin should score the same."""
    model, alg, seed, budget = job; t = time.time(); obj = CVObjective(model, D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"]); U = []; flip = alg.endswith(" mirrored")
    def f(u):
        u = np.clip(1 - u if flip else u, 0, 1); U.append(np.round(u, 5).tolist()); return obj(u)
    b = optimise(alg.replace(" mirrored", ""), f, len(SPACES[model]), budget, 10, seed); params = decode(model, 1 - b.best_u if flip else b.best_u); search = time.time() - t
    m = build(model, params, D["meta_cols"]).fit(D["Xtr"], D["ytr"]); s = full_metrics(D["yte"], m.decision_function(D["Xte"]))
    return {"Model": model, "Algorithm": alg, "Seed": seed, "Budget": budget, "CV F1": b.best_f, "Train F1": f1_score(D["ytr"], m.predict(D["Xtr"]), average="macro"), **s,
            "Seconds": search, "params": params, "U": U, "values": np.round(b.values, 5).tolist()}


def main(argv=None):
    """Paper, step 12: the optimiser study with 10 repeats, and equal-budget tuning of the MLP, SVM and gradient boosting. Resumes if interrupted.

    Rule fixed before the runs: the final setting of every model is the run with the best cross-validated score. Test scores are never used to choose."""
    ap = add_common_args(argparse.ArgumentParser(description=main.__doc__)); ap.add_argument("--models", nargs="+", default=["RBF", "LVQ"]); ap.add_argument("--algorithms", nargs="+", default=list(OPTIMISERS))
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--budget", type=int, default=120); ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--shard", default="0/1", help="i/n: run every n-th search, so that n programs can share the work"); a = ap.parse_args(argv); cfg = config_from_args(a)
    if a.fast: a.budget, a.seeds = 12, 1
    i, n = map(int, a.shard.split("/")); log = cfg.work_dir / f"p2_study_{'_'.join(a.models)}{f'_{i}of{n}' if n > 1 else ''}.jsonl"
    done = {(r["Model"], r["Algorithm"], r["Seed"], r["Budget"]) for f in cfg.work_dir.glob("p2_study_*.jsonl") for r in map(json.loads, f.read_text().splitlines())}
    todo = [j for j in [(m, alg, s, a.budget) for s in range(a.seeds) for m in a.models for alg in a.algorithms][i::n] if j not in done]; print(len(todo), "searches to run,", len(done), "done", flush=True); D.update(phase2_data(cfg))
    with ThreadPoolExecutor(a.workers) as ex:
        for f in as_completed([ex.submit(run, j) for j in todo]):
            r = f.result(); print(f"{r['Model']:4s} {r['Algorithm']:14s} seed {r['Seed']}: CV {r['CV F1']:.4f}  test {r['Test F1']:.4f}  {r['Seconds']:.0f} s", flush=True)
            with open(log, "a") as h: h.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
