import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from sklearn.metrics import classification_report, f1_score
from ham10000.config import CLASSES
from ham10000.phase2 import full_metrics, grouped_cv, lesion_bootstrap, phase2_data, verdict
from ham10000.pipeline import save_table
from ham10000 import plots_phase2 as P
from ham10000.tuning import DEFAULTS, SPACES, CVObjective, build, decode, optimise

LABEL = {"MLP": "MLP feedforward", "MLP-FB": "MLP feedback", "RBF": "RBF network", "LVQ": "LVQ", "ANFIS": "ANFIS"}
D = {}


def _init(cfg):
    D.update(phase2_data(cfg))


def search(job):
    """Random search for the models that are not tuned by the metaheuristics."""
    name, budget = job; b = optimise("Random search", CVObjective(name, D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"]), len(SPACES[name]), budget, seed=0); return name, decode(name, b.best_u), b.best_f


def evaluate(job):
    name, setting, params, folds = job; m = build(name, params, D["meta_cols"]).fit(D["Xtr"], D["ytr"]); S = m.decision_function(D["Xte"])
    row = {"Model": LABEL[name], "Setting": setting, "Train F1": f1_score(D["ytr"], m.predict(D["Xtr"]), average="macro"), **full_metrics(D["yte"], S),
           **grouped_cv(name, params, D["Xtr"], D["ytr"], D["gtr"], D["meta_cols"], folds)}
    row["Train-Test gap"] = row["Train F1"] - row["Test F1"]; row["Verdict"] = verdict(row["Train F1"], row["CV F1"], row["Test F1"]); row["params"] = json.dumps(params)
    return row, S, getattr(m, "loss_curve_", None)


def main(argv=None):
    """Phase 2, step 11: MLP feedforward, MLP feedback, RBF, LVQ and ANFIS, untuned and tuned, with every metric and grouped 5-fold CV. Needs step 10."""
    ap = add_common_args(argparse.ArgumentParser(description=main.__doc__)); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--budget", type=int, default=40); a = ap.parse_args(argv); cfg = config_from_args(a)
    tuned = {m: v["params"] for m, v in json.loads((cfg.results_dir / "p2_best_params.json").read_text()).items()}; budget = 3 if a.fast else a.budget
    _init(cfg)
    with ThreadPoolExecutor(a.workers) as ex:
        for name, p, f in ex.map(search, [(n, budget) for n in ("ANFIS", "MLP-FB", "MLP")]): tuned[name] = p; print(f"{name}: CV {f:.3f} {p}", flush=True)
        out = list(ex.map(evaluate, [(n, s, p, cfg.cv_folds) for n in LABEL for s, p in (("untuned", DEFAULTS[n]), ("tuned", tuned[n]))]))
    T = pd.DataFrame([r for r, _, _ in out]); save_table(T.round(4), cfg.results_dir / "p2_models.csv"); print(T.drop(columns="params").round(3).to_string(index=False)); yte = D["yte"]
    S = {r["Model"]: s for r, s, _ in out if r["Setting"] == "tuned"}; np.savez_compressed(cfg.processed_dir / "p2_test_scores.npz", yte=yte, **{k.replace(" ", "_"): v for k, v in S.items()})
    rep = []
    for n, s in S.items():
        r = classification_report(yte, s.argmax(1), labels=range(7), target_names=CLASSES, output_dict=True, zero_division=0); rep += [{"Model": n, "Class": c, **{k: r[c][k] for k in ("precision", "recall", "f1-score", "support")}} for c in CLASSES]
    save_table(pd.DataFrame(rep).round(4), cfg.results_dir / "p2_per_class.csv"); F = cfg.figures_dir
    lead = T[T["Setting"] == "tuned"].sort_values("CV F1").iloc[-1]["Model"]; B = lesion_bootstrap(yte, {n: s.argmax(1) for n, s in S.items()}, D["gte"], lead); save_table(B.round(4), cfg.results_dir / "p2_bootstrap.csv"); print(B.round(3).to_string(index=False))
    show = T.assign(n=T["Model"] + "\n" + T["Setting"]).set_index("n"); P.model_bars_figure(show, F / "p2_model_comparison.png"); P.confusion_figure(yte, {n: s.argmax(1) for n, s in S.items()}, F / "p2_confusion.png")
    P.roc_figure(yte, S, F / "p2_roc.png"); P.loss_figure({r["Model"]: c for r, _, c in out if c is not None and r["Setting"] == "tuned"}, F / "p2_loss_curves.png")


if __name__ == "__main__":
    main()
