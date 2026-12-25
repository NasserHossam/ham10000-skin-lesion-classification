import sys, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ham10000.config import add_common_args, config_from_args
import json, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from ham10000.config import CLASSES, MEL
from ham10000.plots_phase2 import BLUES, COLORS
from ham10000.tuning import DEFAULTS, OPTIMISERS, SPACES, CVObjective

ALGS = list(OPTIMISERS); SHORT = {"Random search": "RS", "GA": "GA", "PSO": "PSO", "DE": "DE", "GWO": "GWO"}
ACOL = {"Random search": "#666666", "GA": COLORS[0], "PSO": COLORS[1], "DE": COLORS[2], "GWO": COLORS[6]}; MARK = {"Random search": "o", "GA": "s", "PSO": "D", "DE": "^", "GWO": "v"}
MODEL = {"RBF": "RBF network", "SVM": "SVM", "HGB": "Gradient boosting", "MLP": "MLP", "LVQ": "LVQ"}; MCOL = {"RBF": COLORS[1], "SVM": COLORS[0], "HGB": COLORS[6], "MLP": COLORS[2], "LVQ": "#666666"}
GB = {"HGB": "Grad. boosting"}
SYM = {"n_centers": r"H", "width": r"\omega", "ridge": r"\lambda", "tau": r"\tau", "meta": r"\beta", "per_class": r"M", "lr": r"\eta", "decay": r"\delta", "hidden": r"H", "l2": r"\alpha", "C": r"C", "gamma": r"\gamma"}
LONG = {"n_centers": "number of centres", "width": "width factor", "ridge": "ridge strength", "tau": "class-weight exponent", "meta": "metadata weight", "per_class": "prototypes per class", "lr": "learning rate", "decay": "learning-rate decay",
        "hidden": "hidden units", "l2": "$L_2$ penalty", "C": "penalty", "gamma": "kernel parameter", "iters": "boosting rounds", "leaves": "leaves per tree", "min_leaf": "minimum leaf size"}
ORDER = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
COL, FULL = 3.45, 7.1
INK, MUTED = "#191919", "#555555"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#999999", "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": .5, "legend.frameon": False, "lines.linewidth": 1.4, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42, "savefig.pad_inches": .02})


def f3(v, bold=False):
    s = "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"; return rf"\textbf{{{s}}}" if bold else s


def sig(v):
    """Three significant digits, without 1e+03 and with powers of ten below 0.001."""
    if v >= 100: return f"{v:.0f}"
    if v == 0 or v >= .001: return f"{v:.3g}"
    e = int(np.floor(np.log10(v) + 1e-9)); c = round(v / 10 ** e, 1); return rf"$10^{{{e}}}$" if c == 1 else rf"${c:g} \cdot 10^{{{e}}}$"


def pval(p):
    return r"$<$0.001" if p < .001 else f"{p:.3f}"


def table(path, caption, label, cols, head, rows, wide=False, note=None, size=r"\footnotesize", sep=4):
    """One booktabs table. `rows` holds lists of cells, or None for a rule."""
    env = "table*" if wide else "table"
    cell = lambda c: re.sub(r"(^| to )-(?=\d)", r"\1$-$", str(c))                                    # a real minus sign
    body = "\n".join(r"\midrule" if r is None else " & ".join(map(cell, r)) + r" \\" for r in rows)
    note = f"\n\\\\[2pt]\\parbox{{{r'0.92\textwidth' if wide else r'0.96\columnwidth'}}}{{\\footnotesize {note}}}" if note else ""
    path.write_text(f"\\begin{{{env}}}[!t]\n\\caption{{{caption}}}\n\\label{{{label}}}\n\\centering\n{size}\n\\setlength{{\\tabcolsep}}{{{sep}pt}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + " & ".join(head) + f" \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}{note}\n\\end{{{env}}}\n", encoding="utf-8", newline="\n"); print("table", path.name)


def save(fig, path):
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white"); plt.close(fig); print("figure", path.name)


# ------------------------------------------------------------------ static tables
def static_tables(cfg, T):
    m = pd.read_csv(cfg.processed_dir / "meta_processed.csv"); name = {"nv": "melanocytic nevus", "mel": "melanoma$^{*}$", "bkl": "benign keratosis-like lesion", "bcc": "basal cell carcinoma$^{*}$", "akiec": "actinic keratosis, carcinoma in situ$^{*}$", "vasc": "vascular lesion", "df": "dermatofibroma"}
    rows = [[c, name[c], f"{(m.dx == c).sum():,}", f"{100 * (m.dx == c).mean():.1f}", f"{((m.dx == c) & (m.split80 == 'train')).sum():,}", f"{((m.dx == c) & (m.split80 == 'test')).sum():,}"] for c in ORDER]
    table(T / "data.tex", "Classes of HAM10000 and the Lesion-Level Split", "tab:data", "llrrrr", ["Class", "Diagnosis", "Images", r"\%", "Train", "Test"], rows + [None, ["", "total", f"{len(m):,}", "100", f"{(m.split80 == 'train').sum():,}", f"{(m.split80 == 'test').sum():,}"]], note="$^{*}$Malignant or pre-malignant.", sep=3)
    table(T / "features.tex", "The 47 Interpretable Features", "tab:features", r"lp{5.4cm}r", ["Group", "Content", "No."],
          [["Colour (RGB)", "mean, standard deviation and skewness of the three channels", 9], ["Colour (HSV)", "mean and standard deviation of hue, saturation and value", 6], ["Centre and border", "mean RGB of the central half, of the outer frame, and their difference", 9],
           ["Texture", "mean and standard deviation of the gradient, variance of the Laplacian, grey-level entropy", 4], None, ["Age", "years, missing values set to the training median", 1], ["Sex", "female, male, unknown (one column each)", 3], ["Body location", "15 locations (one column each)", 15], None, ["", "total", 47]])
    def num(v):
        """Plain number, or a power of ten (with a factor if needed) when it is very small."""
        if v == 0 or v >= .001: return f"{v:g}"
        e = int(np.floor(np.log10(v) + 1e-9)); c = v / 10 ** e; return rf"$10^{{{e}}}$" if abs(c - 1) < .01 else rf"${c:g} \cdot 10^{{{e}}}$"
    rows = []
    for mod in ("RBF", "LVQ", "MLP", "SVM", "HGB"):
        if rows: rows.append(None)
        for i, (k, lo, hi, kind) in enumerate(SPACES[mod]):
            d = DEFAULTS[mod][k]; d = "1/47" if k == "gamma" else num(d); sy = {("HGB", "lr"): "", ("HGB", "l2"): "", ("MLP", "hidden"): ""}.get((mod, k), f" ${SYM[k]}$" if k in SYM else "")
            rows.append([{"HGB": "GB"}.get(mod, mod) if i == 0 else "", LONG[k] + sy, f"{num(lo)} to {num(hi)}", {"lin": "linear", "log": "log", "int": "integer"}[kind], d])
    table(T / "space.tex", "Search Space and Default Values", "tab:space", "llrlr", ["Model", "Hyperparameter", "Range", "Scale", "Default"], rows)
    table(T / "optparams.tex", "Parameters of the Optimizers", "tab:optparams", r"lp{6.6cm}", ["Method", "Setting"],
          [["All", "budget 120 evaluations, ten repeats"], ["RS", "uniform sampling"], ["GA", "10 individuals, tournament of 3, BLX-0.3 crossover, mutation probability 0.25 with standard deviation 0.12, 2 elites"], ["PSO", "10 particles, inertia 0.9 to 0.4, $c_1 = c_2 = 1.5$, velocity limit 0.3"],
           ["DE", "10 individuals, rand/1/bin, $F = 0.6$, $CR = 0.9$"], ["GWO", "10 wolves, $a$ from 2 to 0"]])


# ------------------------------------------------------------------ result tables
def result_tables(cfg, T):
    r = cfg.results_dir; O = pd.read_csv(r / "paper_optimisers.csv"); M = pd.read_csv(r / "paper_models.csv"); P = pd.read_csv(r / "paper_pairs.csv"); G = pd.read_csv(r / "paper_progress.csv"); H = pd.read_csv(r / "paper_tests.csv").set_index("Model")
    rows = []
    for m in ("RBF", "LVQ"):
        q = O[O.Model == m]; d = M[(M.Model == m) & (M.Setting == "default")].iloc[0]; base = cv_default(r, m)
        if rows: rows.append(None)
        rows.append([m, "default", f3(base), "--", "--", f3(d["Test F1"]), "--", f3(d["ROC-AUC (OvR)"]), f3(d["Melanoma recall"])])
        for _, x in q.iterrows():
            b = lambda k, best: x[k] == best
            rows.append(["", SHORT[x.Algorithm], rf"{f3(x['CV mean'], b('CV mean', q['CV mean'].max()))} $\pm$ {x['CV std']:.3f}", f3(x["CV best"], b("CV best", q["CV best"].max())), f"{x['CV rank']:.1f}", rf"{f3(x['Test mean'], b('Test mean', q['Test mean'].max()))} $\pm$ {x['Test std']:.3f}", f"{x['Test rank']:.1f}", f3(x["AUC"]), f3(x["Melanoma recall"])])
    table(T / "optimisers.tex", "Macro-F1 After Tuning: Ten Repeats per Algorithm, 120 Evaluations Each", "tab:optimisers", "llccccccc", ["Model", "Algorithm", "CV mean $\\pm$ sd", "CV best", "CV rank", "Test mean $\\pm$ sd", "Test rank", "Test AUC", "Melanoma recall"], rows, wide=True,
          note="CV: macro-F1 of the 3-fold search objective. Rank: average rank among the five algorithms over the ten paired repeats (1 is best). Best mean values in bold.")
    rows = []
    for m in ("RBF", "LVQ"):
        if rows: rows.append(None)
        for i, a in enumerate(ALGS[1:]):
            c, t = (P[(P.Model == m) & (P.Score == s) & (P.A == "Random search") & (P.B == a)].iloc[0] for s in ("CV", "Test"))
            rows.append([m if i == 0 else "", a, f"{c['mean B-A']:+.3f}", f"{c['wins B']}/10", f"{c['A12 B over A']:.2f}", pval(c["Holm vs random"]), f"{t['mean B-A']:+.3f}", f"{t['wins B']}/10", pval(t["Holm vs random"])])
    table(T / "tests.tex", "Metaheuristics Against Random Search", "tab:tests", "llccccccc", ["", "", r"\multicolumn{4}{c}{Cross-validated macro-F1}", r"\multicolumn{3}{c}{Test macro-F1} \\ \cmidrule(lr){3-6}\cmidrule(lr){7-9} Model & Method & Gain & Wins & $\hat{A}_{12}$ & $p$ & Gain & Wins & $p$"], rows,
          note="Gain: mean difference to random search over ten paired repeats. $p$: Wilcoxon signed-rank test with Holm correction for four comparisons.", size=r"\scriptsize")
    rows = []
    for m in ("RBF", "LVQ"):
        if rows: rows.append(None)
        for i, (_, x) in enumerate(G[G.Model == m].iterrows()): e = x["median evals to random-search mean"]; rows.append([m if i == 0 else "", SHORT[x.Algorithm]] + [f3(x[f"at {n}"]) for n in (10, 30, 60, 90, 120)] + ["$>$120" if e > 120 else int(e + .5)])
        rows.append(["", r"RS, 240 eval."] + [""] * 4 + [f3(H.loc[m, "random x2"]), ""])
    table(T / "progress.tex", "Best Cross-Validated Macro-F1 Found After a Given Number of Evaluations (Mean of Ten Repeats)", "tab:progress", "llcccccc", ["Model", "Method", "10", "30", "60", "90", "120", "To RS"], rows, note="To RS: median number of evaluations until a run reaches the final mean of random search. RS, 240 eval.: random search with twice the budget, estimated from all pairs of repeats.", size=r"\scriptsize")
    rows = []; fmt = lambda k, v: f"{v:g}" if isinstance(v, int) else sig(v)
    for m in MODEL:
        x = M[(M.Model == m) & (M.Setting == "tuned")].iloc[0]; p = json.loads(x["params"]); a, s = x["Search"].rsplit(" ", 1)
        rows.append([MODEL[m], SHORT[a], f3(x["Search CV"]), "; ".join(LONG[k] + (f" ${SYM[k]}$" if k in SYM and not (m == "HGB" or k == "hidden") else "") + f" {fmt(k, v)}" for k, v in p.items())])
    table(T / "settings.tex", "Selected Setting of Every Model", "tab:settings", r"llcp{11.5cm}", ["Model", "Found by", "CV", "Setting"], rows, wide=True)
    rows = []
    for m in MODEL:
        for s in ("default", "tuned"):
            x = M[(M.Model == m) & (M.Setting == s)].iloc[0]; b = lambda k, hi=True: s == "tuned" and x[k] == (M[M.Setting == "tuned"][k].max() if hi else M[M.Setting == "tuned"][k].min())
            rows.append([MODEL[m] if s == "default" else "", s] + [f3(x[k], b(k)) for k in ("Accuracy",)] + [f3(x["Error rate"], b("Error rate", False))] + [f3(x[k], b(k)) for k in ("Precision (macro)", "Recall (macro)", "Test F1", "ROC-AUC (OvR)", "Melanoma recall")] + [rf"{f3(x['CV5 F1'], b('CV5 F1'))} $\pm$ {x['CV5 F1 sd']:.3f}", f3(x["Train F1"]), f"{x['Gap']:.3f}"])
        rows.append(None)
    table(T / "models.tex", "Final Models on the Test Set (1,995 Images) and in 5-Fold Cross-Validation", "tab:models", "llcccccccccc", ["Model", "Setting", "Accuracy", "Error", "Precision", "Recall", "F1", "AUC", "Mel. recall", "CV F1 $\\pm$ sd", "Train F1", "Gap"], rows[:-1], wide=True,
          note="Precision, recall and F1 are macro averages. Mel. recall: recall of melanoma. CV: lesion-grouped 5-fold cross-validation on the training set. Gap: training F1 minus test F1. Best tuned value per column in bold.")
    B = pd.read_csv(r / "paper_bootstrap.csv").set_index("Model"); rows = [[GB.get(m, MODEL[m]), f3(B.loc[m, "Test F1"]), f"{B.loc[m, 'Low']:.3f}--{B.loc[m, 'High']:.3f}"] + (["--"] * 3 if m == "RBF" else [f"{B.loc[m, 'Lead of RBF']:+.3f}", f"{B.loc[m, 'Lead low']:+.3f} to {B.loc[m, 'Lead high']:+.3f}", f"{B.loc[m, 'Reference better %']:.1f}\\%"]) for m in MODEL]
    table(T / "bootstrap.tex", "Uncertainty of the Test Macro-F1: Lesion Bootstrap With 2,000 Draws", "tab:bootstrap", "lccccc", ["Model", "F1", r"95\% range", "RBF lead", r"95\% range of lead", "RBF better"], rows, size=r"\scriptsize", sep=3)
    C = pd.read_csv(r / "paper_per_class.csv"); piv = C.pivot(index="Class", columns="Model", values="F1"); sup = C[C.Model == "RBF"].set_index("Class").Support
    table(T / "perclass.tex", "F1 of Every Class on the Test Set (Tuned Models)", "tab:perclass", "lrccccc", ["Class", "Images"] + ["RBF", "SVM", "GB", "MLP", "LVQ"], [[c, f"{sup[c]:,}"] + [f"{piv.loc[c, m]:.2f}" if piv.loc[c, m] < piv.loc[c].max() else rf"\textbf{{{piv.loc[c, m]:.2f}}}" for m in MODEL] for c in ORDER])
    A = pd.read_csv(r / "paper_ablation.csv"); rows = []; g = sig
    for m in ("RBF", "LVQ"):
        if rows: rows.append(None)
        for i, (_, x) in enumerate(A[A.Model == m].sort_values("Loss", ascending=False).iterrows()): rows.append([m if i == 0 else "", LONG[x.Setting] + f" ${SYM[x.Setting]}$", g(x.Tuned), g(x.Default), f3(x["CV F1"]), f"{x.Loss:.3f}"])
    table(T / "ablation.tex", "One Tuned Setting Put Back to Its Default (Cross-Validated Macro-F1)", "tab:ablation", "llrrcc", ["Model", "Setting", "Tuned", "Default", "CV F1", "Loss"], rows)
    Q = pd.read_csv(r / "paper_runs.csv"); rows = []
    for m in ("RBF", "LVQ"):
        if rows: rows.append(None)
        w = {k: Q[(Q.Model == m) & Q.Algorithm.isin(ALGS)].pivot(index="Seed", columns="Algorithm", values=k)[ALGS] for k in ("CV F1", "Test F1")}
        rows += [[m if s == 0 else "", s + 1] + [f3(v, v == w[k].loc[s].max()) for k in w for v in w[k].loc[s]] for s in range(10)]
    table(T / "runs.tex", "Macro-F1 of All 100 Searches", "tab:runs", "lc" + "c" * 10, ["", "", r"\multicolumn{5}{c}{Cross-validation}", r"\multicolumn{5}{c}{Test} \\ \cmidrule(lr){3-7}\cmidrule(lr){8-12} Model & Repeat & " + " & ".join([SHORT[a] for a in ALGS] * 2)], rows, wide=True, note="Best value of each repeat in bold. All algorithms of one repeat start from the same ten settings.")
    Z = pd.read_csv(r / "paper_mirror.csv").set_index("Model")
    table(T / "mirror.tex", "GWO on the Normal and on the Mirrored Search Space (Cross-Validated Macro-F1, Ten Repeats)", "tab:mirror", "lccccc", ["Model", "Normal", "Mirrored", "Difference", "Normal better", "$p$"], [[m, f3(Z.loc[m, "GWO"]), f3(Z.loc[m, "GWO mirrored"]), f"{Z.loc[m, 'GWO'] - Z.loc[m, 'GWO mirrored']:+.3f}", f"{Z.loc[m, 'wins GWO']}/{Z.loc[m, 'repeats']}", pval(Z.loc[m, "p"])] for m in ("RBF", "LVQ")], note="$p$: Wilcoxon signed-rank test, not corrected.")
    L = pd.read_csv(r / "paper_leakage.csv"); g = L.groupby(["Model", "Split"]).agg(a=("Accuracy", "mean"), f=("Macro-F1", "mean"), sd=("Macro-F1", "std")); rows = []
    for m in MODEL:
        d = L[L.Model == m].pivot(index="Repeat", columns="Split", values="Macro-F1"); rows.append([GB.get(m, MODEL[m]), f3(g.loc[(m, "image"), "a"]), f3(g.loc[(m, "lesion"), "a"]), f3(g.loc[(m, "image"), "f"]), f3(g.loc[(m, "lesion"), "f"]), f"{(d.image - d.lesion).mean():+.3f}", f"{int((d.image > d.lesion).sum())}/{len(d)}"])
    table(T / "leakage.tex", "The Same Models on Random 80/20 Splits by Image and by Lesion (Mean of Ten Splits)", "tab:leakage", "lcccccc", ["", r"\multicolumn{2}{c}{Accuracy}", r"\multicolumn{4}{c}{Macro-F1} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-7} Model & image & lesion & image & lesion & Rise & Higher"], rows, note="Rise: image-level minus lesion-level score. Higher: number of splits in which the image-level score is higher.")
    S = pd.read_csv(r / "paper_melanoma.csv").set_index("Model")
    table(T / "melanoma.tex", "Melanoma Against All Other Classes and Computing Time (Tuned Models)", "tab:melanoma", "lccccrr", ["", "", r"\multicolumn{3}{c}{Sensitivity at specificity}", "Training", r"Prediction \\ \cmidrule(lr){3-5} Model & AUC & 95\% & 90\% & 80\% & (s) & ($\mu$s/image)"],
          [[GB.get(m, MODEL[m]), f3(S.loc[m, "Melanoma AUC"])] + [f"{S.loc[m, f'sens at {k}% spec']:.2f}" for k in (95, 90, 80)] + [f"{M[(M.Model == m) & (M.Setting == 'tuned')].iloc[0]['Fit s']:.1f}", f"{1000 * M[(M.Model == m) & (M.Setting == 'tuned')].iloc[0]['Predict ms per image']:.1f}"] for m in MODEL], sep=3)


def cv_default(r, m):
    """Search objective of the untuned RBF and LVQ settings (from step 10)."""
    s = pd.read_csv(r / "p2_tuning_summary.csv"); return float(s[(s.Model == m) & s.Algorithm.str.startswith("Lab")]["CV mean"].iloc[0])


# ------------------------------------------------------------------ figures
def fig_samples(cfg, F):
    m = pd.read_csv(cfg.processed_dir / "meta_processed.csv"); X = np.load(cfg.processed_dir / "images_128.npy", mmap_mode="r"); fig, ax = plt.subplots(1, 7, figsize=(FULL, 1.18)); full = {"nv": "nevus", "mel": "melanoma", "bkl": "benign keratosis", "bcc": "basal cell carc.", "akiec": "actinic keratosis", "vasc": "vascular lesion", "df": "dermatofibroma"}
    pick = {"nv": 3, "mel": 7, "bkl": 5, "bcc": 4, "akiec": 6, "vasc": 2, "df": 1}
    for a, c in zip(ax, ORDER):
        i = m.index[(m.dx == c) & (m.dx_type == "histo")][pick[c]]; a.imshow(np.asarray(X[i])); a.set_xticks([]); a.set_yticks([]); a.grid(False); [s.set_visible(False) for s in a.spines.values()]; a.set_xlabel(f"{c}\n{full[c]}", fontsize=7.5, color=INK, linespacing=1.1)
    fig.subplots_adjust(wspace=.05); save(fig, F / "samples.pdf")


def fig_design(F):
    fig, ax = plt.subplots(figsize=(FULL, 2.05)); ax.set_xlim(0, 100); ax.set_ylim(0, 29); ax.axis("off")
    def box(x, y, w, h, t, sub="", fc="#ffffff", ec="#8a8a8a", col=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1", fc=fc, ec=ec, lw=.8)); n = sub.count("\n") + 1 if sub else 0
        ax.text(x + w / 2, y + h / 2 + (1.25 * n if n else 0), t, ha="center", va="center", fontsize=8, fontweight="bold", color=col)
        if sub: ax.text(x + w / 2, y + h / 2 - 1.5, sub, ha="center", va="center" if n == 1 else "center", fontsize=7, color=col if col != INK else MUTED, linespacing=1.15)
    def arrow(a, b, rad=0, col="#555555"): ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7, lw=.9, color=col, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0))
    box(0, 10, 13, 9, "HAM10000", "10,015 images\n7,470 lesions"); box(17, 10, 13, 9, "47 features", "image, age,\nsex, location"); arrow((13.3, 14.5), (16.8, 14.5))
    box(35, 17.5, 14, 9, "Training 80%", "8,020 images\n5,976 lesions", fc="#eaf2fd", ec=COLORS[0]); box(35, 1.5, 14, 9, "Test 20%", "1,995 images\n1,494 lesions", fc="#fdeee7", ec=COLORS[1])
    arrow((30.3, 15.5), (34.7, 21.5)); arrow((30.3, 13.5), (34.7, 6.5)); ax.text(29.4, 20.8, "split by\nlesion", ha="center", fontsize=7, color=MUTED, style="italic", linespacing=1.05)
    ax.add_patch(FancyBboxPatch((53.5, 14.2), 30.5, 14.6, boxstyle="round,pad=0,rounding_size=1", fc="#f7f7f7", ec="#bbbbbb", lw=.7, ls=(0, (3, 2)))); ax.text(68.75, 27.2, "search: 120 evaluations per run", ha="center", va="center", fontsize=7, color=MUTED, style="italic")
    box(54.5, 16, 11.5, 9, "Optimizer", "RS, GA, PSO,\nDE, GWO"); box(71.5, 16, 11.5, 9, "3-fold CV", "grouped by\nlesion"); arrow((66.2, 22), (71.3, 22)); ax.text(68.75, 22.8, r"$\theta$", ha="center", fontsize=8); arrow((71.3, 19.4), (66.2, 19.4)); ax.text(68.75, 17.6, "score", ha="center", fontsize=7, color=MUTED); arrow((49.3, 22), (53.3, 22))
    box(88, 16, 12, 9, "Refit", "best setting on\nall training data"); arrow((84.2, 20.5), (87.8, 20.5)); box(71, 1.5, 29, 9, "Final score", "once on the test images\nlesion bootstrap, class scores, ROC", fc="#fdeee7", ec=COLORS[1]); arrow((94, 15.7), (94, 10.8)); arrow((49.3, 6), (70.7, 6)); save(fig, F / "design.pdf")


def fig_convergence(R, r, F):
    fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.35)); x = np.arange(1, 121)
    for a, m in zip(ax, ("RBF", "LVQ")):
        end = []
        for alg in ALGS:
            H = np.maximum.accumulate(np.stack(R[(R.Model == m) & (R.Algorithm == alg)]["values"]), axis=1); mu, se = H.mean(0), H.std(0, ddof=1) / np.sqrt(len(H)); a.plot(x, mu, color=ACOL[alg], ls="--" if alg == "Random search" else "-", label=SHORT[alg]); a.fill_between(x, mu - se, mu + se, color=ACOL[alg], alpha=.13, lw=0); end.append((mu[-1], alg))
        lo = a.get_ylim()[0]; top = max(e[0] for e in end); lim = (.44, .585) if m == "RBF" else (.405, .455); a.set_ylim(*lim); a.set_xlim(1, 120); a.set_title(f"{MODEL[m]} (default {cv_default(r, m):.3f})"); a.set_xlabel("evaluations"); gap = (lim[1] - lim[0]) * .062; pos = None
        for v, alg in sorted(end, reverse=True): pos = v if pos is None else min(v, pos - gap); a.annotate(SHORT[alg], (120, v), xytext=(124, pos), fontsize=7.5, color=ACOL[alg], va="center", annotation_clip=False, fontweight="bold")
    ax[0].set_ylabel("best CV macro-F1 so far"); fig.subplots_adjust(wspace=.27); save(fig, F / "convergence.pdf")


def fig_dots(R, F):
    fig, ax = plt.subplots(1, 4, figsize=(FULL, 2.1)); r = np.random.default_rng(0)
    for a, (m, k, t) in zip(ax, [("RBF", "CV F1", "RBF, cross-validation"), ("RBF", "Test F1", "RBF, test"), ("LVQ", "CV F1", "LVQ, cross-validation"), ("LVQ", "Test F1", "LVQ, test")]):
        for i, alg in enumerate(ALGS):
            v = R[(R.Model == m) & (R.Algorithm == alg)][k].values; a.scatter(i + r.uniform(-.17, .17, len(v)), v, s=11, color=ACOL[alg], marker=MARK[alg], alpha=.75, linewidths=0); a.plot([i - .3, i + .3], [v.mean()] * 2, color=INK, lw=1.3)
        a.set_xticks(range(5), [SHORT[x] for x in ALGS]); a.set_title(t); a.grid(axis="x", visible=False)
    ax[0].set_ylabel("macro-F1"); fig.subplots_adjust(wspace=.33); save(fig, F / "dots.pdf")


def fig_effects(R, F):
    fig, axs = plt.subplots(2, 5, figsize=(FULL, 3.35), sharey="row")
    for row, m in zip(axs, ("RBF", "LVQ")):
        g = R[(R.Model == m) & (R.Algorithm == "Random search") & R.U.notna()]; U = np.concatenate([np.array(u) for u in g.U]); v = np.concatenate([np.array(x) for x in g["values"]]); best = R[(R.Model == m) & R.Algorithm.isin(ALGS)]
        for j, (a, (k, lo, hi, kind)) in enumerate(zip(row, SPACES[m])):
            val = np.exp(np.log(lo) + U[:, j] * np.log(hi / lo)) if kind == "log" else lo + U[:, j] * (hi - lo); a.scatter(val, v, s=2.5, color="#9db7d8", alpha=.45, linewidths=0, rasterized=True); q = np.clip((U[:, j] * 8).astype(int), 0, 7); mid = (np.arange(8) + .5) / 8
            cx = np.exp(np.log(lo) + mid * np.log(hi / lo)) if kind == "log" else lo + mid * (hi - lo); a.plot(cx, [np.median(v[q == b]) for b in range(8)], color=INK, lw=1.4); a.plot(cx, [np.quantile(v[q == b], .95) for b in range(8)], color=COLORS[1], lw=1.4)
            if kind == "log": a.set_xscale("log"); a.minorticks_off()
            win = [p[k] for p in best.params]; y0, y1 = (0.05, .60) if m == "RBF" else (.05, .47); a.set_ylim(y0, y1); a.plot(win, [y0 + .012 * (y1 - y0) / .5] * len(win), "|", color=COLORS[6], ms=6, mew=.8, clip_on=False); a.set_xlabel(f"{LONG[k]} ${SYM[k]}$", fontsize=7.5)
        row[0].set_ylabel(f"{m}: CV macro-F1")
    h = [plt.Line2D([], [], color=INK, lw=1.4), plt.Line2D([], [], color=COLORS[1], lw=1.4), plt.Line2D([], [], color=COLORS[6], marker="|", ls="", ms=6)]; fig.legend(h, ["median", "95th percentile", "settings chosen by the 50 searches"], loc="upper center", ncol=3, bbox_to_anchor=(.5, .97)); fig.subplots_adjust(wspace=.13, hspace=.48); save(fig, F / "effects.pdf")


def fig_landscape(r, F):
    L = pd.read_csv(r / "paper_landscape.csv").pivot(index="n_centers", columns="width", values="CV F1").sort_index(ascending=False); fig, a = plt.subplots(figsize=(COL, 2.45)); a.imshow(L, cmap=BLUES, vmin=.1, vmax=.62, aspect="auto"); a.grid(False)
    for i in range(L.shape[0]):
        for j in range(L.shape[1]): v = L.values[i, j]; a.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color="white" if v > .45 else INK, fontweight="bold" if v == L.values.max() else "normal")
    a.set_xticks(range(L.shape[1]), [f"{c:g}" for c in L.columns]); a.set_yticks(range(L.shape[0]), L.index); a.set_xlabel(r"width factor $\omega$"); a.set_ylabel(r"number of centres $H$"); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0)
    save(fig, F / "landscape.pdf")


def fig_cvtest(R, F):
    fig, ax = plt.subplots(1, 2, figsize=(COL, 1.85))
    for a, m in zip(ax, ("RBF", "LVQ")):
        for alg in ALGS: g = R[(R.Model == m) & (R.Algorithm == alg)]; a.scatter(g["CV F1"], g["Test F1"], s=11, color=ACOL[alg], marker=MARK[alg], alpha=.8, linewidths=0, label=SHORT[alg])
        a.set_title(m); a.set_xlabel("CV macro-F1")
    ax[0].set_ylabel("test macro-F1"); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=5, bbox_to_anchor=(.52, .93), handletextpad=0, columnspacing=.9); fig.subplots_adjust(wspace=.38); save(fig, F / "cvtest.pdf")


def fig_models(r, F):
    M = pd.read_csv(r / "paper_models.csv"); M = M[M.Setting == "tuned"].set_index("Model"); fig, a = plt.subplots(figsize=(COL, 2.1)); w = .3
    for k, (c, col, lab) in enumerate([("Train F1", "#c9c9c9", "training"), ("CV5 F1", COLORS[0], "5-fold CV"), ("Test F1", COLORS[1], "test")]):
        x = np.arange(5) + (k - 1) * w; v = [M.loc[m, c] for m in MODEL]; a.bar(x, v, w * .92, color=col, label=lab); [a.text(i, y + .012, f"{y:.2f}"[1:], ha="center", fontsize=6.3, color=INK) for i, y in zip(x, v)]
    a.set_xticks(range(5), ["RBF", "SVM", "GB", "MLP", "LVQ"]); a.set_ylabel("macro-F1"); a.set_ylim(0, 1.05); a.grid(axis="x", visible=False); a.legend(loc="lower center", ncol=3, bbox_to_anchor=(.5, .97)); save(fig, F / "models.pdf")


def fig_confusion(cfg, F):
    z = np.load(cfg.processed_dir / "paper_test_scores.npz"); idx = [CLASSES.index(c) for c in ORDER]; fig, ax = plt.subplots(1, 4, figsize=(FULL, 1.95))
    for a, m in zip(ax, ("RBF", "SVM", "MLP", "LVQ")):
        C = confusion_matrix(z["yte"], z[m].argmax(1), labels=idx); N = C / C.sum(1, keepdims=True); a.imshow(N, cmap=BLUES, vmin=0, vmax=1); a.grid(False); a.set_title(MODEL[m]); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(length=0)
        for i in range(7):
            for j in range(7): a.text(j, i, f"{C[i, j]}", ha="center", va="center", fontsize=5.8, color="white" if N[i, j] > .5 else INK)
        a.set_xticks(range(7), ORDER, fontsize=6.3, rotation=45); a.set_yticks(range(7), ORDER if a is ax[0] else [""] * 7, fontsize=6.8); a.set_xlabel("predicted class")
    ax[0].set_ylabel("true class"); fig.subplots_adjust(wspace=.08); save(fig, F / "confusion.pdf")


def fig_roc(cfg, F):
    z = np.load(cfg.processed_dir / "paper_test_scores.npz"); fig, a = plt.subplots(figsize=(COL, 2.6)); y = z["yte"] == MEL
    for m in MODEL: fpr, tpr, _ = roc_curve(y, z[m][:, MEL]); a.plot(fpr, tpr, color=MCOL[m], lw=1.3, ls="--" if m == "LVQ" else "-", label=f"{MODEL[m]} ({roc_auc_score(y, z[m][:, MEL]):.3f})")
    a.plot([0, 1], [0, 1], color="#bbbbbb", lw=.8, ls=":"); a.set_xlabel("1 $-$ specificity"); a.set_ylabel("sensitivity (melanoma)"); a.legend(loc="lower right", title="AUC", title_fontsize=7.5); a.set_xlim(0, 1); a.set_ylim(0, 1.01); save(fig, F / "roc.pdf")


def fig_leakage(r, F):
    L = pd.read_csv(r / "paper_leakage.csv"); fig, ax = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for a, k in zip(ax, ("Accuracy", "Macro-F1")):
        for i, m in enumerate(MODEL):
            g = L[L.Model == m].groupby("Split")[k].mean(); a.plot([g.lesion, g.image], [i, i], color="#bbbbbb", lw=2, zorder=1); a.scatter(g.lesion, i, s=22, color=COLORS[0], zorder=2, label="by lesion" if i == 0 else None); a.scatter(g.image, i, s=22, color=COLORS[1], marker="D", zorder=2, label="by image" if i == 0 else None)
        a.set_title({"Accuracy": "accuracy"}.get(k, "macro-F1")); a.grid(axis="y", visible=False)
    ax[0].set_yticks(range(5), ["RBF", "SVM", "GB", "MLP", "LVQ"]); ax[0].invert_yaxis(); fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, .94)); fig.subplots_adjust(wspace=.12); save(fig, F / "leakage.pdf")


def main(argv=None):
    """Paper, step 14: every table (LaTeX) and figure (PDF) of the paper, made from the files of steps 12 and 13."""
    ap = add_common_args(argparse.ArgumentParser(description=main.__doc__)); ap.add_argument("--only", nargs="+"); a = ap.parse_args(argv); cfg = config_from_args(a); r = cfg.results_dir; P = r.parent / "paper"; T, F = P / "tables", P / "figures"; T.mkdir(parents=True, exist_ok=True); F.mkdir(exist_ok=True); R = None
    def runs():
        nonlocal R
        if R is None:
            import importlib.util; s = importlib.util.spec_from_file_location("ev", Path(__file__).with_name("13_paper_evaluation.py")); ev = importlib.util.module_from_spec(s); s.loader.exec_module(ev); R = ev.load_runs(cfg)
        return R
    jobs = {"static": lambda: static_tables(cfg, T), "tables": lambda: result_tables(cfg, T), "samples": lambda: fig_samples(cfg, F), "design": lambda: fig_design(F), "convergence": lambda: fig_convergence(runs(), r, F), "dots": lambda: fig_dots(runs(), F), "effects": lambda: fig_effects(runs(), F),
            "landscape": lambda: fig_landscape(r, F), "cvtest": lambda: fig_cvtest(runs(), F), "models": lambda: fig_models(r, F), "confusion": lambda: fig_confusion(cfg, F), "roc": lambda: fig_roc(cfg, F), "leakage": lambda: fig_leakage(r, F)}
    for k in a.only or jobs: jobs[k]()


if __name__ == "__main__":
    main()
