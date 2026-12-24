"""Phase 2 clustering: hierarchical agglomerative, K-means, fuzzy c-means, self-organizing map and DBSCAN.

Clustering never sees the diagnosis. The labels are used only afterwards, to describe the clusters (ARI, NMI, purity)
and to name each cluster by its majority TRAINING class, which turns a clustering into a (weak) classifier.
"""
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans
from sklearn.metrics import (accuracy_score, adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, f1_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.neighbors import NearestNeighbors


class FuzzyCMeans:
    """Fuzzy c-means (Bezdek). U[i, k] is the membership of sample i in cluster k; every row sums to 1."""

    def __init__(self, k=7, m=1.5, max_iter=200, tol=1e-4, seed=42):
        self.k, self.m, self.max_iter, self.tol, self.seed = k, m, max_iter, tol, seed

    def membership(self, X):
        logd = np.log(np.maximum(euclidean_distances(X, self.centers_, squared=True), 1e-12)) / (self.m - 1)
        A = np.exp(-(logd - logd.min(1, keepdims=True)))                       # log form: stable when m is close to 1
        return A / A.sum(1, keepdims=True)

    def fit(self, X):
        self.centers_ = KMeans(self.k, n_init=1, max_iter=5, random_state=self.seed).fit(X).cluster_centers_
        U = self.membership(X)
        for self.n_iter_ in range(1, self.max_iter + 1):
            Um = U ** self.m; self.centers_ = (Um.T @ X) / Um.sum(0)[:, None]
            new = self.membership(X); change = np.abs(new - U).max(); U = new
            if change < self.tol: break
        self.U_, self.labels_ = U, U.argmax(1)
        self.fpc_ = float((U ** 2).sum() / len(X))                             # partition coefficient, 1/k (fuzzy) to 1 (crisp)
        self.entropy_ = float(-(U * np.log(U + 1e-12)).sum() / len(X) / np.log(self.k))    # 0 (crisp) to 1 (fuzzy)
        return self

    def predict(self, X):
        return self.membership(X).argmax(1)


class SOM:
    """Self-organizing map on a rows x cols grid, trained with the batch algorithm.

    Competition: every sample finds its best-matching unit (BMU). Cooperation: a Gaussian neighbourhood on the grid.
    Adaptation: each unit moves to the neighbourhood-weighted mean of the samples. The radius shrinks every epoch.
    """

    def __init__(self, rows=12, cols=12, epochs=40, sigma=(5.0, 0.7), seed=42):
        self.rows, self.cols, self.epochs, self.sigma, self.seed = rows, cols, epochs, sigma, seed
        self.grid = np.array([(r, c) for r in range(rows) for c in range(cols)], float)

    def fit(self, X):
        r = np.random.default_rng(self.seed); self.W_ = X[r.choice(len(X), len(self.grid), replace=len(X) < len(self.grid))].astype(float)
        G2 = euclidean_distances(self.grid, squared=True); self.qe_curve_ = []
        for t in range(self.epochs):
            s = self.sigma[0] * (self.sigma[1] / self.sigma[0]) ** (t / max(1, self.epochs - 1)); H = np.exp(-G2 / (2 * s * s))
            bmu, dist = self._bmu(X); self.qe_curve_.append(float(dist.mean()))
            hits = np.bincount(bmu, minlength=len(self.grid)); total = np.zeros_like(self.W_); np.add.at(total, bmu, X)
            self.W_ = (H @ total) / np.maximum(H @ hits, 1e-12)[:, None]
        return self

    def _bmu(self, X):
        D = euclidean_distances(X, self.W_); b = D.argmin(1); return b, D[np.arange(len(X)), b]

    def predict(self, X):
        return self._bmu(X)[0]

    def quantization_error(self, X):
        return float(self._bmu(X)[1].mean())

    def topographic_error(self, X):
        """Share of samples whose two closest units are not neighbours on the grid."""
        two = np.argsort(euclidean_distances(X, self.W_), 1)[:, :2]
        return float((np.abs(self.grid[two[:, 0]] - self.grid[two[:, 1]]).max(1) > 1).mean())

    def u_matrix(self):
        """Mean distance of every unit to its grid neighbours: high values are borders between clusters."""
        W = self.W_.reshape(self.rows, self.cols, -1); U = np.zeros((self.rows, self.cols))
        for i in range(self.rows):
            for j in range(self.cols):
                near = [(a, b) for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)) if 0 <= a < self.rows and 0 <= b < self.cols]
                U[i, j] = np.mean([np.linalg.norm(W[i, j] - W[a, b]) for a, b in near])
        return U


def purity(labels, y):
    return sum(np.bincount(y[labels == c]).max() for c in np.unique(labels)) / len(y)


def majority_map(labels, y):
    """Cluster -> most frequent training class."""
    return {int(c): int(np.bincount(y[labels == c]).argmax()) for c in np.unique(labels)}


def describe(name, setting, X, labels, y, test_labels=None, yte=None, sil_sub=3000):
    """One row of the comparison table. Internal indices ignore DBSCAN noise (label -1)."""
    m = labels != -1; k = len(np.unique(labels[m])); row = {"Method": name, "Setting": setting, "Clusters": k, "Noise %": 100 * float((~m).mean())}
    row["Largest cluster %"] = 100 * np.bincount(labels[m]).max() / len(labels) if m.any() else np.nan
    if 2 <= k < m.sum():
        row["Silhouette"] = silhouette_score(X[m], labels[m], sample_size=min(sil_sub, int(m.sum())), random_state=0)
        row["Davies-Bouldin"] = davies_bouldin_score(X[m], labels[m]); row["Calinski-Harabasz"] = calinski_harabasz_score(X[m], labels[m])
    row["ARI"], row["NMI"], row["Purity"] = adjusted_rand_score(y, labels), normalized_mutual_info_score(y, labels), purity(labels, y)
    if test_labels is not None:
        mp = majority_map(labels, y); default = int(np.bincount(y).argmax()); p = np.array([mp.get(int(c), default) for c in test_labels])
        row["Test acc"], row["Test macro-F1"] = accuracy_score(yte, p), f1_score(yte, p, average="macro")
    return row


def centroids(X, labels):
    ids = np.unique(labels[labels != -1]); return np.stack([X[labels == c].mean(0) for c in ids]), ids


def nearest_centroid(X, labels, Xnew):
    C, ids = centroids(X, labels); return ids[euclidean_distances(Xnew, C).argmin(1)]


def kmeans_sweep(X, ks=range(2, 13), seed=42):
    """Inertia and internal indices for a range of k (elbow and silhouette plots)."""
    rows = []
    for k in ks:
        km = KMeans(k, n_init=5, random_state=seed).fit(X)
        rows.append({"k": k, "Inertia": km.inertia_, "Silhouette": silhouette_score(X, km.labels_, sample_size=min(3000, len(X)), random_state=0),
                     "Davies-Bouldin": davies_bouldin_score(X, km.labels_), "Calinski-Harabasz": calinski_harabasz_score(X, km.labels_)})
    return pd.DataFrame(rows)


def dbscan_sweep(X, min_samples=10, quantiles=(.2, .35, .5, .65, .8, .9)):
    """DBSCAN for eps values read from the sorted k-distance curve. Returns (table, sorted k-distances)."""
    kd = np.sort(NearestNeighbors(n_neighbors=min_samples).fit(X).kneighbors(X)[0][:, -1]); rows = []
    for q in quantiles:
        eps = float(np.quantile(kd, q)); lab = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X); m = lab != -1; k = len(np.unique(lab[m]))
        s = silhouette_score(X[m], lab[m], sample_size=min(3000, int(m.sum())), random_state=0) if k >= 2 else np.nan
        rows.append({"k-distance quantile": q, "eps": eps, "Clusters": k, "Noise %": 100 * float((~m).mean()), "Silhouette (no noise)": s,
                     "Largest cluster %": 100 * np.bincount(lab[m]).max() / len(X) if m.any() else 0.0})
    return pd.DataFrame(rows), kd


def pick_eps(table, max_noise=30.0):
    """eps with the best silhouette among settings that find 2+ clusters and call at most `max_noise` % of the points noise.

    If no setting qualifies, the eps at the 80% quantile of the k-distance curve is used."""
    ok = table[(table["Clusters"] >= 2) & (table["Noise %"] <= max_noise)]
    if len(ok): return float(ok.loc[ok["Silhouette (no noise)"].idxmax(), "eps"])
    return float(table.iloc[(table["k-distance quantile"] - .8).abs().argmin()]["eps"])


def dbscan_assign(X, labels, core, eps, Xnew):
    """A new point joins the cluster of its nearest core point if that is within eps; otherwise it is noise."""
    if len(core) == 0: return np.full(len(Xnew), -1)
    d, i = NearestNeighbors(n_neighbors=1).fit(X[core]).kneighbors(Xnew)
    return np.where(d[:, 0] <= eps, labels[core[i[:, 0]]], -1)


def compare_all(X, y, Xte, yte, k=7, seed=42, linkages=("ward", "average", "complete", "single"), fcm_m=(1.1, 1.25, 1.5, 2.0),
                som_grid=(12, 12), som_epochs=40):
    """Run every method on the same data. Returns (table, details needed for the figures)."""
    rows, det = [], {}
    for method in linkages:
        Z = linkage(X, method); lab = fcluster(Z, k, "maxclust") - 1
        rows.append(describe("Agglomerative", f"{method} linkage, k={k}", X, lab, y, nearest_centroid(X, lab, Xte), yte))
        if method == "ward": det["ward_Z"], det["Agglomerative (Ward)"] = Z, lab
        del Z
    km = KMeans(k, n_init=10, random_state=seed).fit(X); det["K-means"] = km.labels_
    rows.append(describe("K-means", f"k={k}", X, km.labels_, y, km.predict(Xte), yte))
    best = None
    for m in fcm_m:
        fc = FuzzyCMeans(k, m, seed=seed).fit(X); r = describe("Fuzzy c-means", f"k={k}, m={m}", X, fc.labels_, y, fc.predict(Xte), yte)
        r["FPC"], r["Fuzzy entropy"] = fc.fpc_, fc.entropy_; rows.append(r)
        if best is None or r.get("Silhouette", -1) > best[0]: best = (r.get("Silhouette", -1), m, fc)
    det["Fuzzy c-means"], det["fcm"] = best[2].labels_, best[2]
    som = SOM(*som_grid, epochs=som_epochs, seed=seed).fit(X); bmu, bte = som.predict(X), som.predict(Xte); det["som"], det["som_bmu"] = som, bmu
    unit = fcluster(linkage(som.W_, "ward"), k, "maxclust") - 1; det["SOM"], det["som_unit_cluster"] = unit[bmu], unit
    qe, te = som.quantization_error(X), som.topographic_error(X)
    r = describe("SOM", f"{som_grid[0]}x{som_grid[1]} units grouped into {k}", X, unit[bmu], y, unit[bte], yte); r["Quantization error"], r["Topographic error"] = qe, te; rows.append(r)
    rows.append(describe("SOM", f"{som_grid[0]}x{som_grid[1]} units, one cluster each", X, bmu, y, bte, yte))
    sweep, kd = dbscan_sweep(X); eps = pick_eps(sweep); db = DBSCAN(eps=eps, min_samples=10).fit(X); det["DBSCAN"], det["db_sweep"], det["kdist"], det["eps"] = db.labels_, sweep, kd, eps
    rows.append(describe("DBSCAN", f"eps={eps:.2f}, min_samples=10", X, db.labels_, y, dbscan_assign(X, db.labels_, db.core_sample_indices_, eps, Xte), yte))
    return pd.DataFrame(rows), det
