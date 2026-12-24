import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import json, time
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from ham10000.phase2 import full_metrics, phase2_data
from ham10000.pipeline import save_table
from ham10000.plots_phase2 import convergence_figure, tuning_dots_figure
from ham10000.tuning import DEFAULTS, OPTIMISERS, SPACES, CVObjective, build, decode, optimise

D = {}


def _init(cfg):
    D.update(phase2_data(cfg))


def run(job):
    """One search: tune on the training set by grouped CV, refit the best setting on all training data, score once on the test set."""
    model, alg, seed, budget, pop = job; t = time.time(); obj = CVObjective(model, D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"])
    b = optimise(alg, obj, len(SPACES[model]), budget, pop, seed); params = decode(model, b.best_u)
    m = build(model, params, D["meta_cols"]).fit(D["Xtr"], D["ytr"]); s = full_metrics(D["yte"], m.decision_function(D["Xte"]))
    return {"Model": model, "Algorithm": alg, "Seed": seed, "Budget": budget, "CV macro-F1": b.best_f, "Test macro-F1": s["Test F1"], "Test acc": s["Accuracy"],
            "Test AUC": s["ROC-AUC (OvR)"], "Melanoma recall": s["Melanoma recall"], "Train macro-F1": f1_score(D["ytr"], m.predict(D["Xtr"]), average="macro"),
            "Seconds": time.time() - t, "params": params, "history": b.history}


def main(argv=None):
    """Phase 2, step 10: tune the RBF network and LVQ with GA, PSO, DE, GWO and random search (same budget, several seeds). Resumes if interrupted."""
    ap = add_common_args(argparse.ArgumentParser(description=main.__doc__)); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--budget", type=int, default=120); ap.add_argument("--pop", type=int, default=10); a = ap.parse_args(argv); cfg = config_from_args(a)
    if a.fast: a.budget, a.pop, a.seeds = 12, 5, 1
    log = cfg.work_dir / "p2_tuning_runs.jsonl"; done = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
    key = lambda r: (r["Model"], r["Algorithm"], r["Seed"], r["Budget"]); have = {key(r) for r in done}
    jobs = [(m, alg, s, a.budget, a.pop) for s in range(a.seeds) for m in ("RBF", "LVQ") for alg in OPTIMISERS]; todo = [j for j in jobs if j[:4] not in have]; print(len(todo), "searches to run,", len(jobs) - len(todo), "already done", flush=True)
    _init(cfg)
    if todo:                                                  # threads: the heavy code releases the GIL and the data is shared, which saves memory
        with ThreadPoolExecutor(a.workers) as ex:
            for f in as_completed([ex.submit(run, j) for j in todo]):
                r = f.result(); done.append(r); print(f"{r['Model']:4s} {r['Algorithm']:14s} seed {r['Seed']}: CV {r['CV macro-F1']:.3f}  test {r['Test macro-F1']:.3f}  {r['Seconds']:.0f} s", flush=True)
                with open(log, "a") as h: h.write(json.dumps(r) + "\n")
    wanted = {j[:4] for j in jobs}; R = pd.DataFrame([r for r in done if key(r) in wanted]); order = {n: i for i, n in enumerate(OPTIMISERS)}
    R = R.sort_values(["Model", "Algorithm", "Seed"], key=lambda c: c.map(order) if c.name == "Algorithm" else c, ignore_index=True)
    save_table(R.drop(columns=["history", "params"]).assign(params=R["params"].map(json.dumps)).round(4), cfg.results_dir / "p2_tuning_runs.csv")
    cv0, te0 = {}, {}
    for m in ("RBF", "LVQ"):                                                       # the untuned lab settings, scored the same way
        cv0[m] = CVObjective(m, D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"]).score(DEFAULTS[m]); te0[m] = full_metrics(D["yte"], build(m, DEFAULTS[m], D["meta_cols"]).fit(D["Xtr"], D["ytr"]).decision_function(D["Xte"]))["Test F1"]
    S = R.groupby(["Model", "Algorithm"], sort=False).agg(**{"CV mean": ("CV macro-F1", "mean"), "CV best": ("CV macro-F1", "max"), "Test mean": ("Test macro-F1", "mean"), "Test std": ("Test macro-F1", "std"),
                                                             "Test AUC": ("Test AUC", "mean"), "Melanoma recall": ("Melanoma recall", "mean"), "Seconds": ("Seconds", "mean")}).reset_index()
    base = pd.DataFrame([{"Model": m, "Algorithm": "Lab settings (untuned)", "CV mean": cv0[m], "CV best": cv0[m], "Test mean": te0[m]} for m in cv0]); S = pd.concat([S, base]).sort_values("Model", kind="stable", ascending=False)
    save_table(S.round(4), cfg.results_dir / "p2_tuning_summary.csv"); print(S.round(3).to_string(index=False))
    best = {m: R.loc[R[R["Model"] == m]["CV macro-F1"].idxmax()] for m in ("RBF", "LVQ")}      # chosen by CV on training data, never by test score
    (cfg.results_dir / "p2_best_params.json").write_text(json.dumps({m: {"params": r["params"], "algorithm": r["Algorithm"], "seed": int(r["Seed"]), "cv": r["CV macro-F1"]} for m, r in best.items()}, indent=2))
    curves = {m: {alg: np.array(R[(R["Model"] == m) & (R["Algorithm"] == alg)]["history"].tolist()) for alg in OPTIMISERS} for m in ("RBF", "LVQ")}
    convergence_figure(curves, cv0, cfg.figures_dir / "p2_tuning_convergence.png"); tuning_dots_figure(R, te0, cfg.figures_dir / "p2_tuning_test.png")


if __name__ == "__main__":
    main()
