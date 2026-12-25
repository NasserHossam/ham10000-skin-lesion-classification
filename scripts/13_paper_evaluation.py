import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import itertools, json, time
import numpy as np, pandas as pd
from scipy.stats import friedmanchisquare, rankdata, spearmanr, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support, roc_curve
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from ham10000.config import CLASSES, MEL
from ham10000.phase2 import full_metrics, lesion_bootstrap, phase2_data
from ham10000.tuning import DEFAULTS, OPTIMISERS, SPACES, CVObjective, build

ALGS, NAMES, SEEDS = list(OPTIMISERS), ["RBF", "SVM", "HGB", "MLP", "LVQ"], 10


def load_runs(cfg):
    """All searches of step 12. The first log that holds a run wins, so a search is never counted twice."""
    out = {}
    for f in sorted(cfg.work_dir.glob("p2_study_*.jsonl")):
        for r in map(json.loads, f.read_text().splitlines()): out.setdefault((r["Model"], r["Algorithm"], r["Seed"]), r)
    return pd.DataFrame(out.values()).sort_values(["Model", "Algorithm", "Seed"], ignore_index=True)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); q = np.empty(len(p)); q[o] = np.minimum(1, np.maximum.accumulate(p[o] * np.arange(len(p), 0, -1))); return q


def a12(x, y):
    """Vargha-Delaney effect size: chance that a value of x is larger than a value of y."""
    return float(np.mean(np.sign(np.subtract.outer(x, y)) * .5 + .5))


def stats(R, out):
    """Tables of the optimiser comparison: scores, ranks, paired tests against random search, progress over the budget, random search with twice the budget."""
    rows, tests, prog, pairs = [], [], [], []
    for m in ("RBF", "LVQ"):
        T = R[(R["Model"] == m) & R["Algorithm"].isin(ALGS)]; cv = T.pivot(index="Seed", columns="Algorithm", values="CV F1")[ALGS]; te = T.pivot(index="Seed", columns="Algorithm", values="Test F1")[ALGS]
        assert cv.shape == (SEEDS, 5) and cv.notna().all().all(), f"{m}: incomplete study {cv.notna().sum().to_dict()}"
        rk, rt = rankdata(-cv.values, axis=1).mean(0), rankdata(-te.values, axis=1).mean(0); base = cv["Random search"].values
        two = np.array([max(a, b) for a, b in itertools.combinations(base, 2)])                          # random search with 240 evaluations: best of two repeats
        for i, a in enumerate(ALGS):
            g = T[T["Algorithm"] == a]
            rows.append({"Model": m, "Algorithm": a, "CV mean": cv[a].mean(), "CV std": cv[a].std(), "CV worst": cv[a].min(), "CV best": cv[a].max(), "CV rank": rk[i], "Test mean": te[a].mean(), "Test std": te[a].std(),
                         "Test rank": rt[i], "AUC": g["ROC-AUC (OvR)"].mean(), "Melanoma recall": g["Melanoma recall"].mean(), "Accuracy": g["Accuracy"].mean()})
            H = np.maximum.accumulate(np.stack(g["values"]), axis=1); hit = [int(np.argmax(h >= base.mean())) + 1 if h[-1] >= base.mean() else 999 for h in H]
            prog.append({"Model": m, "Algorithm": a, **{f"at {n}": H[:, n - 1].mean() for n in (10, 30, 60, 90, 120)}, "median evals to random-search mean": float(np.median(hit)), "never": hit.count(999)})
        h = {"Model": m, "Friedman CV": friedmanchisquare(*cv.values.T).pvalue, "chi2 CV": friedmanchisquare(*cv.values.T).statistic, "Friedman test": friedmanchisquare(*te.values.T).pvalue, "chi2 test": friedmanchisquare(*te.values.T).statistic,
             "Friedman CV without random": friedmanchisquare(*cv[ALGS[1:]].values.T).pvalue, "random x2": two.mean(), "CV-test spearman": spearmanr(T["CV F1"], T["Test F1"]).statistic, "CV-test pearson": np.corrcoef(T["CV F1"], T["Test F1"])[0, 1]}
        tests.append(h)
        for kind, M in (("CV", cv), ("Test", te)):
            P = [(a, b) for a, b in itertools.combinations(ALGS, 2)]; p = [wilcoxon(M[a], M[b]).pvalue for a, b in P]; vs = [k for k, (a, b) in enumerate(P) if a == "Random search"]; q = holm(p); qv = holm([p[k] for k in vs])
            for k, (a, b) in enumerate(P):
                pairs.append({"Model": m, "Score": kind, "A": a, "B": b, "mean B-A": (M[b] - M[a]).mean(), "wins B": int((M[b] > M[a]).sum()), "A12 B over A": a12(M[b].values, M[a].values), "p": p[k], "Holm all pairs": q[k], "Holm vs random": qv[vs.index(k)] if k in vs else np.nan})
    for n, t in (("paper_optimisers", rows), ("paper_tests", tests), ("paper_progress", prog), ("paper_pairs", pairs)): pd.DataFrame(t).round(5).to_csv(out / f"{n}.csv", index=False)
    mir = R[R["Algorithm"].isin(["GWO", "GWO mirrored"])]
    if (mir["Algorithm"] == "GWO mirrored").any():
        z = []
        for m, g in mir.groupby("Model"):
            q = g.pivot(index="Seed", columns="Algorithm", values="CV F1").dropna()
            if q.shape[1] == 2: z.append({"Model": m, "GWO": q["GWO"].mean(), "GWO mirrored": q["GWO mirrored"].mean(), "repeats": len(q), "wins GWO": int((q["GWO"] > q["GWO mirrored"]).sum()), "p": wilcoxon(q["GWO"], q["GWO mirrored"]).pvalue})
        pd.DataFrame(z).round(5).to_csv(out / "paper_mirror.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(pd.DataFrame(tests).round(4).T.to_string()); print(pd.DataFrame(prog).round(4).to_string(index=False)); P = pd.DataFrame(pairs); print(P[P["A"] == "Random search"].round(4).to_string(index=False))


def best_settings(R):
    """Rule fixed before the runs: per model, the search with the best cross-validated score."""
    B = R[R["Algorithm"].isin(ALGS)]; return {m: B.loc[B[B["Model"] == m]["CV F1"].idxmax()] for m in NAMES if (B["Model"] == m).any()}


def cv_scores(name, params, D, seeds):
    acc, f1 = [], []
    for s in seeds:
        for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(D["Xtr"], D["ytr"], D["gtr"]):
            p = build(name, params, D["meta_cols"]).fit(D["Xtr"][tr], D["ytr"][tr]).predict(D["Xtr"][va]); acc.append(accuracy_score(D["ytr"][va], p)); f1.append(f1_score(D["ytr"][va], p, average="macro"))
    return np.array(acc), np.array(f1)


def final(R, D, out, cache):
    """Untuned and tuned models: test metrics, 5-fold CV, class scores, lesion bootstrap, ROC points, time."""
    best, rows, cls, S, folds, seen = best_settings(R), [], [], {}, {}, []
    for m in best:
        for kind, p in (("default", DEFAULTS[m]), ("tuned", best[m]["params"])):
            mod = build(m, p, D["meta_cols"]); t = time.perf_counter(); mod.fit(D["Xtr"], D["ytr"]); fit = time.perf_counter() - t; t = time.perf_counter(); s = mod.decision_function(D["Xte"]); pred = time.perf_counter() - t
            acc, f1 = cv_scores(m, p, D, [42]); tr = f1_score(D["ytr"], mod.predict(D["Xtr"]), average="macro"); q = full_metrics(D["yte"], s)
            rows.append({"Model": m, "Setting": kind, "Search": "-" if kind == "default" else f"{best[m]['Algorithm']} {best[m]['Seed']}", "Search CV": np.nan if kind == "default" else best[m]["CV F1"], **q, "Train F1": tr, "CV5 acc": acc.mean(), "CV5 acc sd": acc.std(), "CV5 F1": f1.mean(), "CV5 F1 sd": f1.std(),
                         "Gap": tr - q["Test F1"], "Fit s": fit, "Predict ms per image": 1000 * pred / len(D["yte"]), "params": json.dumps(p)}); print(m, kind, {k: round(v, 3) for k, v in rows[-1].items() if isinstance(v, float)}, flush=True)
            if kind == "tuned":
                S[m] = s; folds[m] = f1; pr = precision_recall_fscore_support(D["yte"], s.argmax(1), labels=range(7), zero_division=0); cls += [{"Model": m, "Class": c, "Precision": pr[0][i], "Recall": pr[1][i], "F1": pr[2][i], "Support": pr[3][i]} for i, c in enumerate(CLASSES)]
                fpr, tpr, _ = roc_curve(D["yte"] == MEL, s[:, MEL]); seen.append({"Model": m, "Melanoma AUC": np.trapezoid(tpr, fpr), **{f"sens at {int(100 * sp)}% spec": tpr[fpr <= 1 - sp + 1e-9].max() for sp in (.95, .9, .8)}})
    pd.DataFrame(rows).round(5).to_csv(out / "paper_models.csv", index=False); pd.DataFrame(cls).round(4).to_csv(out / "paper_per_class.csv", index=False); pd.DataFrame(seen).round(4).to_csv(out / "paper_melanoma.csv", index=False)
    lesion_bootstrap(D["yte"], {m: s.argmax(1) for m, s in S.items()}, D["gte"], "RBF").round(5).to_csv(out / "paper_bootstrap.csv", index=False); np.savez_compressed(cache, yte=D["yte"], **S)
    print(pd.read_csv(out / "paper_bootstrap.csv").round(3).to_string(index=False)); print(pd.DataFrame(seen).round(3).to_string(index=False))


def ablation(R, D, out):
    """Each tuned RBF and LVQ setting put back to its default, and wider ranges for the RBF network."""
    best, rows = best_settings(R), []
    for m in ("RBF", "LVQ"):
        obj, p = CVObjective(m, D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"]), best[m]["params"]; full = obj.score(p)
        rows += [{"Model": m, "Setting": k, "Tuned": p[k], "Default": DEFAULTS[m][k], "CV F1": (v := obj.score({**p, k: DEFAULTS[m][k]})), "Loss": full - v} for k in p]
    pd.DataFrame(rows).round(5).to_csv(out / "paper_ablation.csv", index=False); print(pd.DataFrame(rows).round(4).to_string(index=False), flush=True)
    obj, p = CVObjective("RBF", D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"]), best["RBF"]["params"]; H, W = [10, 20, 40, 80, 150, 300, 600], [.3, .5, 1, 1.5, 2.5, 4, 8]
    G = [{"n_centers": h, "width": w, "CV F1": obj.score({**p, "n_centers": h, "width": w})} for h in H for w in W]; pd.DataFrame(G).round(5).to_csv(out / "paper_landscape.csv", index=False); print(pd.DataFrame(G).pivot(index="n_centers", columns="width", values="CV F1").round(3).to_string())


def leakage(R, D, out, repeats=10):
    """The same tuned settings scored on random 80/20 splits by image and by lesion."""
    X, y, g = np.vstack([D["Xtr"], D["Xte"]]), np.r_[D["ytr"], D["yte"]], np.r_[D["gtr"], D["gte"]]; best, rows = best_settings(R), []
    for s in range(repeats):
        for kind, split in (("image", next(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y))), ("lesion", next(StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y, g)))):
            tr, te = split; mu, sd = X[tr].mean(0), X[tr].std(0); sd[sd == 0] = 1; A, B = ((X[i] - mu) / sd for i in (tr, te)); shared = np.isin(g[te], g[tr])
            for m in best:
                p = build(m, best[m]["params"], D["meta_cols"]).fit(A, y[tr]).predict(B); rows.append({"Model": m, "Split": kind, "Repeat": s, "Accuracy": accuracy_score(y[te], p), "Macro-F1": f1_score(y[te], p, average="macro"), "Shared test images %": 100 * shared.mean(),
                                                                                                          "Accuracy shared": accuracy_score(y[te][shared], p[shared]) if shared.any() else np.nan, "Accuracy not shared": accuracy_score(y[te][~shared], p[~shared])})
        print("repeat", s, flush=True)
    T = pd.DataFrame(rows).round(5); T.to_csv(out / "paper_leakage.csv", index=False); print(T.groupby(["Model", "Split"])[["Accuracy", "Macro-F1", "Shared test images %"]].agg(["mean", "std"]).round(4).to_string())


def main(argv=None):
    """Paper, step 13: statistics of the optimiser study, final models, ablation and the split experiment. Needs step 12."""
    ap = add_common_args(argparse.ArgumentParser(description=main.__doc__)); ap.add_argument("--stages", nargs="+", default=["stats", "final", "ablation", "leakage"]); a = ap.parse_args(argv); cfg = config_from_args(a); R = load_runs(cfg); out = cfg.results_dir
    if "stats" in a.stages:
        stats(R, out); R.assign(params=R["params"].map(json.dumps)).drop(columns=["U", "values"]).round(5).to_csv(out / "paper_runs.csv", index=False)
    D = phase2_data(cfg) if set(a.stages) - {"stats"} else None
    if "final" in a.stages: final(R, D, out, cfg.processed_dir / "paper_test_scores.npz")
    if "ablation" in a.stages: ablation(R, D, out)
    if "leakage" in a.stages: leakage(R, D, out)


if __name__ == "__main__":
    main()
