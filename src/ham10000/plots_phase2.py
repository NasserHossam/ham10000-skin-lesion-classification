"""Phase 2 figures (static PNG). File names start with p2_ so nothing from Phase 1 is overwritten."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from .config import CLASSES, MEL

# colour-blind-checked categorical order; scatter plots use at most the first three
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
GROUP_NAMES = ["Nevus (nv)", "Malignant or pre-malignant (mel, bcc, akiec)", "Other benign (bkl, df, vasc)"]
CLASS_GROUP = np.array([1, 1, 2, 2, 1, 0, 2])            # order of CLASSES: akiec bcc bkl df mel nv vasc

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "legend.frameon": False, "lines.linewidth": 2})


def _save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig); print("saved", path)


def _bare(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)


def _group_scatter(ax, Z, y, title):
    g = CLASS_GROUP[y]
    for k in range(3):
        m = g == k; ax.scatter(Z[m, 0], Z[m, 1], s=7, color=COLORS[k], alpha=.55, linewidths=0, label=GROUP_NAMES[k], rasterized=True)
    ax.set_title(title); _bare(ax)


def k_selection_figure(sweep, db_sweep, kdist, eps, path):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
    for a, col, t in [(ax[0], "Inertia", "K-means: inertia (elbow)"), (ax[1], "Silhouette", "K-means: silhouette (higher is better)")]:
        a.plot(sweep["k"], sweep[col], color=COLORS[0], marker="o", ms=5); a.set_title(t); a.set_xlabel("Number of clusters k"); a.set_xticks(sweep["k"])
    ax[2].plot(np.arange(len(kdist)), kdist, color=COLORS[0]); ax[2].axhline(eps, color=MUTED, lw=1.5, ls=(0, (6, 4)))
    ax[2].annotate(f"chosen eps = {eps:.2f}", (0, eps), xytext=(4, 4), textcoords="offset points", color=MUTED)
    ax[2].set_title("DBSCAN: distance to the 10th neighbour"); ax[2].set_xlabel("Lesions, sorted by distance"); fig.tight_layout(); _save(fig, path)


def dendrogram_figure(Z, k, path):
    fig, ax = plt.subplots(figsize=(10, 3.6)); cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2
    dendrogram(Z, truncate_mode="lastp", p=40, ax=ax, color_threshold=0, above_threshold_color=COLORS[0], leaf_font_size=7, leaf_rotation=90)
    ax.axhline(cut, color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.annotate(f"cut into {k} clusters", (0, cut), xytext=(4, 4), textcoords="offset points", color=MUTED)
    ax.grid(False, axis="x"); ax.set_title("Ward dendrogram (last 40 merges)"); ax.set_ylabel("Merge distance"); ax.set_xlabel("Lesions in each branch"); _save(fig, path)


def cluster_scatter_figure(Z2, y, labels: dict, path):
    """Before clustering (diagnosis groups) and after clustering (one panel per method) in the same PCA plane."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4)); axes = axes.ravel(); _group_scatter(axes[0], Z2, y, "Before clustering: true diagnosis group")
    for ax, (name, lab) in zip(axes[1:], labels.items()):
        ids = [c for c in np.unique(lab) if c != -1]; big = sorted(ids, key=lambda c: -(lab == c).sum())[:8]
        rest = ~np.isin(lab, big); ax.scatter(*Z2[rest].T, s=6, color="#bdbdbd", alpha=.6, linewidths=0, rasterized=True)
        for n, c in enumerate(big):
            m = lab == c; ax.scatter(*Z2[m].T, s=7, color=COLORS[n], alpha=.5, linewidths=0, rasterized=True)
        for n, c in enumerate(big):
            ax.annotate(str(n + 1), np.median(Z2[lab == c], 0), ha="center", va="center", fontsize=9, fontweight="bold",
                        bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=COLORS[n], lw=1.5))
        noise = (lab == -1).sum(); ax.set_title(f"{name}: {len(ids)} cluster{'s' if len(ids) != 1 else ''}" + (f", {noise} noise (grey)" if noise else "")); _bare(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, markerscale=2.5, bbox_to_anchor=(.5, -.05), title="Colours of the first panel only; in the other panels colours and numbers mark clusters")
    fig.tight_layout(rect=(0, .03, 1, 1)); _save(fig, path)


def composition_figure(y, labels: dict, path):
    """Share of every diagnosis inside each cluster. If clusters matched diagnoses, the rows would differ strongly."""
    names = list(labels); fig, axes = plt.subplots(1, len(names), figsize=(3.1 * len(names), 3.9)); base = np.bincount(y, minlength=7) / len(y)
    for ax, name in zip(np.atleast_1d(axes), names):
        lab = labels[name]; ids = sorted(np.unique(lab), key=lambda c: (c == -1, -(lab == c).sum()))[:8]
        M = np.array([np.bincount(y[lab == c], minlength=7) / (lab == c).sum() for c in ids] + [base]); ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
        for i in range(len(M)):
            for j in range(7):
                if M[i, j] >= .005: ax.text(j, i, f"{100 * M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if M[i, j] > .55 else INK)
        ax.set_xticks(range(7), CLASSES, rotation=60); ax.grid(False); ax.set_title(name)
        ax.set_yticks(range(len(M)), [("noise" if c == -1 else f"{n + 1}") + f" (n={(lab == c).sum()})" for n, c in enumerate(ids)] + ["all lesions"]); ax.axhline(len(M) - 1.5, color="white", lw=4)
    fig.suptitle("Diagnoses inside each cluster (% of the cluster)", x=0.01, ha="left", fontsize=11, fontweight="bold"); fig.tight_layout(); _save(fig, path)


def som_figure(som, bmu, y, unit_cluster, path):
    shape = (som.rows, som.cols); hits = np.bincount(bmu, minlength=len(som.grid)); sick = np.bincount(bmu, weights=(CLASS_GROUP[y] == 1), minlength=len(som.grid))
    share = np.where(hits > 0, 100 * sick / np.maximum(hits, 1), np.nan); fig, axes = plt.subplots(1, 3, figsize=(12, 3.9))
    for ax, M, t in [(axes[0], som.u_matrix(), "U-matrix: distance to neighbouring units"), (axes[1], hits.reshape(shape), "Hits: lesions per unit"),
                     (axes[2], share.reshape(shape), "Malignant or pre-malignant lesions per unit (%)")]:
        im = ax.imshow(M, cmap=BLUES); fig.colorbar(im, ax=ax, fraction=.046, pad=.03); ax.set_title(t); _bare(ax)
    C = unit_cluster.reshape(shape)                                             # borders between the grouped units
    for i in range(shape[0]):
        for j in range(shape[1]):
            if j + 1 < shape[1] and C[i, j] != C[i, j + 1]: axes[0].plot([j + .5] * 2, [i - .5, i + .5], color=COLORS[1], lw=1.6)
            if i + 1 < shape[0] and C[i, j] != C[i + 1, j]: axes[0].plot([j - .5, j + .5], [i + .5] * 2, color=COLORS[1], lw=1.6)
    axes[0].set_xlabel("Orange lines: borders of the 7 unit groups"); fig.tight_layout(); _save(fig, path)


def embedding_figure(emb: dict, y, scores: dict, path):
    n = len(emb); fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(3.1 * ((n + 1) // 2), 6.6)); axes = axes.ravel()
    for ax, (name, Z) in zip(axes, emb.items()):
        _group_scatter(ax, Z, y, name + (f"\ntrustworthiness {scores[name]:.2f}" if name in scores else ""))
        lo, hi = np.percentile(Z, [1, 99], axis=0); pad = 0.12 * (hi - lo) + 1e-9            # a few far-away points would squash the rest into a dot
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0]); ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    for ax in axes[n:]: ax.axis("off")
    h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=3, markerscale=2.5, bbox_to_anchor=(.5, -.04), title="Axes are limited to the middle 98% of the points of each map"); fig.tight_layout(rect=(0, .03, 1, 1)); _save(fig, path)


def convergence_figure(curves: dict, defaults: dict, path):
    """curves[model][algorithm] = array (seeds x evaluations) of the best cross-validated macro-F1 so far."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.6 * len(curves), 3.8))
    for ax, (model, algs) in zip(np.atleast_1d(axes), curves.items()):
        for c, (alg, H) in zip(COLORS, algs.items()): ax.plot(np.arange(1, H.shape[1] + 1), H.mean(0), color=c, label=alg)
        ax.axhline(defaults[model], color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.annotate(f"lab settings {defaults[model]:.3f}", (1, defaults[model]), xytext=(4, 4), textcoords="offset points", color=MUTED)
        ax.set_title(f"{model}: best cross-validated macro-F1 so far"); ax.set_xlabel("Evaluations used (mean over search seeds)")
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1)); fig.tight_layout(); _save(fig, path)


def tuning_dots_figure(runs, defaults_test: dict, path):
    models = [m for m in ("RBF", "LVQ") if m in set(runs["Model"])]; algs = list(dict.fromkeys(runs["Algorithm"])); fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 3), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), models):
        for i, a in enumerate(algs):
            v = runs[(runs["Model"] == model) & (runs["Algorithm"] == a)]["Test macro-F1"].values
            ax.scatter(v, [i] * len(v), s=36, color=COLORS[0], alpha=.55, linewidths=0, label="One search run" if i == 0 else None)
            ax.scatter(v.mean(), i, marker="|", s=320, color=INK, linewidths=2.2, label="Mean" if i == 0 else None)
        ax.axvline(defaults_test[model], color=MUTED, lw=1.5, ls=(0, (6, 4))); ax.set_yticks(range(len(algs)), algs); ax.set_ylim(len(algs) - .4, -.6)
        ax.set_title(f"{model}: test macro-F1 of the tuned model"); ax.set_xlabel(f"Dashed line: lab settings, {defaults_test[model]:.3f}")
    np.atleast_1d(axes)[-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1)); fig.tight_layout(); _save(fig, path)


def model_bars_figure(tab, path, title="Train, cross-validation and test macro-F1"):
    fig, ax = plt.subplots(figsize=(11, 3.9)); x = np.arange(len(tab)); w = .26
    for i, (col, lab) in enumerate([("Train F1", "Train"), ("CV F1", "5-fold CV"), ("Test F1", "Test")]):
        b = ax.bar(x + (i - 1) * w, tab[col], w, color=COLORS[i], edgecolor="white", linewidth=1.5, label=lab)
        if lab == "Test": ax.bar_label(b, fmt="%.2f", padding=2, fontsize=8, color=INK)
    ax.set_xticks(x, [n.replace(" ", "\n") for n in tab.index]); ax.grid(False, axis="x"); ax.set_ylim(0, 1); ax.set_title(title); ax.legend(ncol=3, loc="upper right"); fig.tight_layout(); _save(fig, path)


def confusion_figure(yte, preds: dict, path):
    n = len(preds); fig, axes = plt.subplots(1, n, figsize=(3.15 * n, 3.7), sharey=True)
    for ax, (name, p) in zip(np.atleast_1d(axes), preds.items()):
        C = confusion_matrix(yte, p, labels=range(7)); R = C / np.maximum(C.sum(1, keepdims=True), 1); ax.imshow(R, cmap=BLUES, vmin=0, vmax=1)
        for i in range(7):
            for j in range(7): ax.text(j, i, C[i, j], ha="center", va="center", fontsize=7, color="white" if R[i, j] > .55 else INK)
        ax.set_xticks(range(7), CLASSES, rotation=60); ax.set_yticks(range(7), CLASSES); ax.grid(False); ax.set_title(name); ax.set_xlabel("Predicted")
    np.atleast_1d(axes)[0].set_ylabel("True diagnosis"); fig.suptitle("Test confusion matrices (counts; shade = share of the true class)", x=.01, y=1.03, ha="left", fontsize=11, fontweight="bold"); fig.tight_layout(); _save(fig, path)


def roc_figure(yte, scores: dict, path):
    """Left: melanoma against the rest for every model. Right: one curve per class for the model with the best macro AUC."""
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.4)); auc = {n: np.mean([roc_auc_score(yte == k, S[:, k]) for k in range(7)]) for n, S in scores.items()}; best = max(auc, key=auc.get)
    for c, (n, S) in zip(COLORS, scores.items()):
        f, t, _ = roc_curve(yte == MEL, S[:, MEL]); ax[0].plot(f, t, color=c, label=f"{n} (AUC {roc_auc_score(yte == MEL, S[:, MEL]):.2f})")
    for k, c in enumerate(CLASSES):
        f, t, _ = roc_curve(yte == k, scores[best][:, k]); ax[1].plot(f, t, color=COLORS[k], label=f"{c} (AUC {roc_auc_score(yte == k, scores[best][:, k]):.2f})")
    for a, t in zip(ax, ["Melanoma against the rest, all models", f"Every class, {best}"]):
        a.plot([0, 1], [0, 1], color="#bbbbbb", lw=1); a.set_title(t); a.set_xlabel("False positive rate"); a.set_ylabel("True positive rate"); a.legend(loc="lower right", fontsize=8); a.set_aspect("equal")
    fig.tight_layout(); _save(fig, path)


def loss_figure(curves: dict, path):
    fig, axes = plt.subplots(1, len(curves), figsize=(3.6 * len(curves), 3))
    for ax, (n, v) in zip(np.atleast_1d(axes), curves.items()):
        ax.plot(range(1, len(v) + 1), v, color=COLORS[0]); ax.set_title(f"{n}: training loss"); ax.set_xlabel("Epoch")
    fig.tight_layout(); _save(fig, path)
