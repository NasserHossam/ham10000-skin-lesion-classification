"""Phase 2 models written from scratch in NumPy: RBF network, LVQ, MLP (feedforward and feedback) and ANFIS.

All of them share the same small interface: fit(X, y), decision_function(X) -> one score per class, predict(X).
`tau` controls the class weighting: 0 = every image counts the same, 1 = fully balanced classes.
"""
import numpy as np
from numba import njit
from sklearn.cluster import KMeans
from sklearn.feature_selection import f_classif
from sklearn.metrics.pairwise import euclidean_distances

N_CLASSES = 7


def sample_weights(y, tau=1.0, n_classes=N_CLASSES):
    """Weight of every sample, proportional to (1 / class frequency) ** tau and with mean 1."""
    count = np.maximum(np.bincount(y, minlength=n_classes), 1)
    w = (len(y) / (n_classes * count)) ** tau
    w = w[y]
    return w / w.mean()


def softmax(Z):
    E = np.exp(Z - Z.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)


class _Classifier:
    def predict(self, X):
        return self.decision_function(X).argmax(1)


# ------------------------------------------------------------------ RBF network
class RBFNet(_Classifier):
    """K-means centres -> Gaussian hidden units -> linear output layer solved by weighted ridge regression.

    The width of unit j is `width` times the mean distance of the training points of cluster j to its centre
    (the rule used in Lab 8, which is width = 1).
    """

    def __init__(self, n_centers=40, width=1.0, ridge=1e-3, tau=0.0, seed=42, n_classes=N_CLASSES):
        self.n_centers, self.width, self.ridge, self.tau = int(n_centers), width, ridge, tau
        self.seed, self.n_classes = seed, n_classes

    def _phi(self, X):
        D2 = euclidean_distances(X, self.centers_, squared=True)
        return np.hstack([np.exp(-D2 / (2 * self.radii_ ** 2)), np.ones((len(X), 1), X.dtype)])

    def fit(self, X, y):
        H = min(self.n_centers, len(X))
        km = KMeans(H, n_init=1, max_iter=50, random_state=self.seed).fit(X)
        dist = np.linalg.norm(X - km.cluster_centers_[km.labels_], axis=1)
        size = np.bincount(km.labels_, minlength=H)
        mean = np.bincount(km.labels_, weights=dist, minlength=H) / np.maximum(size, 1)
        overall = max(dist.mean(), 1e-6)
        radii = np.where((size > 1) & (mean > 1e-3 * overall), mean, overall)      # fallback for one-point clusters
        self.centers_, self.radii_ = km.cluster_centers_, (self.width * radii).astype(X.dtype)
        Phi, T, w = self._phi(X).astype(np.float64), np.eye(self.n_classes)[y], sample_weights(y, self.tau, self.n_classes)
        A = (Phi * w[:, None]).T @ Phi + self.ridge * np.eye(Phi.shape[1])
        self.W_ = np.linalg.solve(A, (Phi * w[:, None]).T @ T)
        return self

    def decision_function(self, X):
        return self._phi(X) @ self.W_


# ------------------------------------------------------------------ LVQ
@njit(cache=True, fastmath=True, nogil=True)
def _lvq_pass(X, y, P, L, order, lr, low, high):
    """One pass of LVQ1: the winning prototype moves towards samples of its own class and away from the others.

    Prototypes are kept inside the range of the training data. Without this, repeated pushes with a large learning
    rate grow like (1 + lr) ** n and the prototypes run off to infinity."""
    for i in order:
        best, win = np.inf, 0
        for j in range(P.shape[0]):
            d = 0.0
            for k in range(X.shape[1]):
                t = X[i, k] - P[j, k]
                d += t * t
            if d < best:
                best, win = d, j
        step = lr if L[win] == y[i] else -lr
        for k in range(X.shape[1]):
            P[win, k] = min(max(P[win, k] + step * (X[i, k] - P[win, k]), low[k]), high[k])


class LVQ(_Classifier):
    """LVQ1 (Kohonen). `tau` > 0 shows rare classes more often; init 'random' is the Lab 10 version."""

    def __init__(self, per_class=2, lr=0.1, decay=0.95, epochs=20, tau=0.0, init="random", seed=42, n_classes=N_CLASSES):
        self.per_class, self.lr, self.decay, self.epochs, self.tau = int(per_class), lr, decay, epochs, tau
        self.init, self.seed, self.n_classes = init, seed, n_classes

    def fit(self, X, y):
        X = np.ascontiguousarray(X, dtype=np.float32); rng = np.random.default_rng(self.seed); P, L = [], []
        for c in range(self.n_classes):
            Xc = X[y == c]; k = min(self.per_class, len(Xc))
            if k == 0: continue
            P.append(KMeans(k, n_init=1, random_state=self.seed).fit(Xc).cluster_centers_ if self.init == "kmeans"
                     else Xc[rng.choice(len(Xc), k, replace=False)])
            L += [c] * k
        self.P_, self.L_ = np.vstack(P).astype(np.float32).copy(), np.array(L)
        p = sample_weights(y, self.tau, self.n_classes); p = p / p.sum(); lr = self.lr; low, high = X.min(0), X.max(0)
        for _ in range(self.epochs):
            order = rng.choice(len(X), len(X), p=p) if self.tau > 0 else rng.permutation(len(X))
            _lvq_pass(X, y.astype(np.int64), self.P_, self.L_, order, np.float32(lr), low, high)
            lr *= self.decay
        return self

    def decision_function(self, X):
        """Relative distance (d_other - d_own) / (d_other + d_own), in [-1, 1]; largest for the winning class."""
        D = euclidean_distances(X.astype(np.float32), self.P_)
        own = np.stack([D[:, self.L_ == c].min(1) if (self.L_ == c).any() else np.full(len(X), 1e6) for c in range(self.n_classes)], 1)
        two = np.sort(own, 1)[:, :2]
        other = np.where(own == two[:, :1], two[:, 1:], two[:, :1])
        return (other - own) / (other + own + 1e-12)


# ------------------------------------------------------------------ optimiser shared by the MLP and ANFIS
class _Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m, self.v = [np.zeros_like(a) for a in params], [np.zeros_like(a) for a in params]

    def step(self, grads):
        self.t += 1
        for a, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            a -= self.lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


# ------------------------------------------------------------------ MLP, feedforward and feedback
class MLP(_Classifier):
    """One hidden layer of tanh units with a softmax output, trained by back-propagation (Adam, mini-batches).

    steps = 1  feedforward network: h = tanh(xW + b)
    steps > 1  feedback (Elman-type) network: h_t = tanh(xW + h_{t-1}U + b), h_0 = 0, for t = 1..steps. The hidden layer
               is fed back to itself while the input is held fixed, and the output reads the last state.
               Gradients are back-propagated through all steps.
    """

    def __init__(self, hidden=32, lr=3e-3, l2=1e-3, tau=1.0, steps=1, epochs=40, batch=256, seed=42, n_classes=N_CLASSES):
        self.hidden, self.lr, self.l2, self.tau, self.steps = int(hidden), lr, l2, tau, int(steps)
        self.epochs, self.batch, self.seed, self.n_classes = epochs, batch, seed, n_classes

    def _init(self, d, dtype=np.float32):
        r = np.random.default_rng(self.seed); H, K = self.hidden, self.n_classes
        self.W = (r.normal(size=(d, H)) / np.sqrt(d)).astype(dtype); self.b = np.zeros(H, dtype)
        self.V = (r.normal(size=(H, K)) / np.sqrt(H)).astype(dtype); self.c = np.zeros(K, dtype)
        self.U = (0.5 * r.normal(size=(H, H)) / np.sqrt(H)).astype(dtype)
        self.params = [self.W, self.b, self.V, self.c] + ([self.U] if self.steps > 1 else [])

    def _states(self, X):
        base = X @ self.W + self.b; h = [np.tanh(base)]
        for _ in range(self.steps - 1): h.append(np.tanh(base + h[-1] @ self.U))
        return h

    def loss_and_grads(self, X, y, w):
        """Weighted cross-entropy + L2 penalty, and its gradient for every parameter."""
        n = len(X); h = self._states(X); P = softmax(h[-1] @ self.V + self.c)
        loss = -(w * np.log(P[np.arange(n), y] + 1e-12)).sum() / n
        d = P.copy(); d[np.arange(n), y] -= 1; d *= w[:, None] / n
        gV, gc = h[-1].T @ d, d.sum(0); gW, gb, gU = np.zeros_like(self.W), np.zeros_like(self.b), np.zeros_like(self.U)
        back = d @ self.V.T
        for t in range(self.steps - 1, -1, -1):
            z = back * (1 - h[t] ** 2); gW += X.T @ z; gb += z.sum(0)
            if t > 0: gU += h[t - 1].T @ z; back = z @ self.U.T
        weights = [self.W, self.V] + ([self.U] if self.steps > 1 else [])
        loss += 0.5 * self.l2 * sum((a ** 2).sum() for a in weights)
        grads = [gW + self.l2 * self.W, gb, gV + self.l2 * self.V, gc]
        if self.steps > 1: grads.append(gU + self.l2 * self.U)
        return loss, grads

    def fit(self, X, y):
        X = X.astype(np.float32); self._init(X.shape[1]); w = sample_weights(y, self.tau, self.n_classes).astype(np.float32)
        r = np.random.default_rng(self.seed + 1); opt = _Adam(self.params, self.lr); self.loss_curve_ = []
        for _ in range(self.epochs):
            order, total = r.permutation(len(X)), 0.0
            for s in range(0, len(X), self.batch):
                i = order[s:s + self.batch]; loss, g = self.loss_and_grads(X[i], y[i], w[i]); opt.step(g); total += loss * len(i)
            self.loss_curve_.append(total / len(X))
        return self

    def decision_function(self, X):
        return softmax(self._states(X.astype(np.float32))[-1] @ self.V + self.c)


# ------------------------------------------------------------------ ANFIS
class ANFIS(_Classifier):
    """First-order Takagi-Sugeno neuro-fuzzy classifier with hybrid learning (Jang, 1993).

    Rule r:  IF x1 is A_r1 AND ... AND xd is A_rd  THEN score_k = p_rk . x + q_rk   (one linear output per class)
    A_ri are Gaussian membership functions. A full grid of rules would need m**d rules, so the rules are placed on
    K-means clusters (scatter partition). The `n_inputs` features with the largest ANOVA-F on the training data are used.
    Every epoch solves the consequents by weighted least squares and then moves the centres and widths by gradient descent.
    """

    def __init__(self, n_rules=8, n_inputs=10, lr=0.02, ridge=1.0, tau=1.0, epochs=25, seed=42, n_classes=N_CLASSES):
        self.n_rules, self.n_inputs, self.lr, self.ridge, self.tau = int(n_rules), int(n_inputs), lr, ridge, tau
        self.epochs, self.seed, self.n_classes = epochs, seed, n_classes

    def firing(self, X):
        """Normalised rule strengths (product of memberships, computed in log space)."""
        d = X[:, None, :] - self.C[None]
        return softmax(-0.5 * ((d / np.exp(self.logS)[None]) ** 2).sum(2)), d

    def _design(self, G, X):
        Xb = np.hstack([X, np.ones((len(X), 1))])
        return (G[:, :, None] * Xb[:, None, :]).reshape(len(X), -1)

    def _solve(self, G, X, T, w):
        A = self._design(G, X); Aw = A * w[:, None]
        self.Q = np.linalg.solve(Aw.T @ A + self.ridge * np.eye(A.shape[1]), Aw.T @ T)
        return A @ self.Q

    def loss_and_grads(self, X, T, w):
        """Weighted squared error and its gradient for the premise parameters (consequents fixed)."""
        G, d = self.firing(X); n = len(X); Xb = np.hstack([X, np.ones((n, 1))])
        F = np.einsum("nj,rjk->nrk", Xb, self.Q.reshape(len(self.C), Xb.shape[1], -1))       # output of every rule
        err = (np.einsum("nr,nrk->nk", G, F) - T) * w[:, None] / n
        loss = 0.5 * (err * err * n / np.maximum(w, 1e-12)[:, None]).sum()
        g = np.einsum("nk,nrk->nr", err, F); s = G * (g - (G * g).sum(1, keepdims=True)); v = np.exp(-2 * self.logS)
        return loss, [np.einsum("nr,nri->ri", s, d) * v, np.einsum("nr,nri->ri", s, d ** 2) * v]

    def fit(self, X, y):
        F = np.nan_to_num(f_classif(X, y)[0]); self.inputs_ = np.argsort(F)[::-1][:min(self.n_inputs, X.shape[1])]
        X = X[:, self.inputs_].astype(np.float64); T = np.eye(self.n_classes)[y]; w = sample_weights(y, self.tau, self.n_classes)
        km = KMeans(self.n_rules, n_init=3, random_state=self.seed).fit(X); self.C = km.cluster_centers_.copy()
        S = np.stack([X[km.labels_ == r].std(0) if (km.labels_ == r).sum() > 1 else X.std(0) for r in range(self.n_rules)])
        self.logS = np.log(np.clip(S, 0.3, None) * np.sqrt(X.shape[1]) / 2)                  # wide enough for rules to overlap
        opt = _Adam([self.C, self.logS], self.lr); self.loss_curve_ = []
        for _ in range(self.epochs):
            self._solve(self.firing(X)[0], X, T, w)
            loss, g = self.loss_and_grads(X, T, w); self.loss_curve_.append(loss); opt.step(g)
            np.clip(self.logS, np.log(0.2), np.log(20), out=self.logS)
        self._solve(self.firing(X)[0], X, T, w)
        return self

    def decision_function(self, X):
        X = X[:, self.inputs_].astype(np.float64)
        return self._design(self.firing(X)[0], X) @ self.Q


# ------------------------------------------------------------------ metadata weight for the distance-based models
class ScaledColumns(_Classifier):
    """Multiply some columns by a constant before a distance-based model.

    After standardisation a rare location (one-hot) has values above 10 and dominates Euclidean distances, so the weight
    of the sex and location columns is treated as a hyperparameter of the RBF network and LVQ.
    """

    def __init__(self, model, cols, scale):
        self.model, self.cols, self.scale = model, cols, scale

    def _t(self, X):
        X = X.astype(np.float32, copy=True); X[:, self.cols] *= self.scale; return X

    def fit(self, X, y):
        self.model.fit(self._t(X), y); return self

    def decision_function(self, X):
        return self.model.decision_function(self._t(X))
