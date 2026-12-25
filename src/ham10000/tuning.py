"""Phase 2 hyperparameter tuning with metaheuristics: GA, PSO, DE and GWO, with random search as the control.

Every optimiser maximises f(u) over the unit cube [0, 1]^d and gets exactly the same number of evaluations, so the
comparison is about how well the budget is used. f is the macro-F1 of a lesion-grouped cross-validation inside the
TRAINING set; the test set is never seen here.
"""
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from .neural import ANFIS, LVQ, MLP, RBFNet, ScaledColumns
from .references import BoostRef, SVMRef

# name, low, high, scale
SPACES = {
    "RBF": [("n_centers", 10, 300, "int"), ("width", 0.3, 4.0, "log"), ("ridge", 1e-4, 1e2, "log"),
            ("tau", 0.0, 1.0, "lin"), ("meta", 0.0, 1.0, "lin")],
    "LVQ": [("per_class", 1, 12, "int"), ("lr", 0.005, 0.5, "log"), ("decay", 0.80, 1.0, "lin"),
            ("tau", 0.0, 1.0, "lin"), ("meta", 0.0, 1.0, "lin")],
    "MLP": [("hidden", 8, 128, "int"), ("lr", 5e-4, 2e-2, "log"), ("l2", 1e-5, 1e-1, "log"), ("tau", 0.0, 1.0, "lin")],
    "MLP-FB": [("hidden", 8, 128, "int"), ("lr", 5e-4, 2e-2, "log"), ("l2", 1e-5, 1e-1, "log"), ("tau", 0.0, 1.0, "lin"),
               ("steps", 2, 5, "int")],
    "ANFIS": [("n_rules", 3, 20, "int"), ("n_inputs", 4, 20, "int"), ("ridge", 1e-2, 1e2, "log"), ("tau", 0.0, 1.0, "lin")],
    "SVM": [("C", 0.1, 1e3, "log"), ("gamma", 1e-3, 1.0, "log"), ("tau", 0.0, 1.0, "lin"), ("meta", 0.0, 1.0, "lin")],
    "HGB": [("lr", 0.01, 0.3, "log"), ("iters", 50, 300, "int"), ("leaves", 4, 63, "int"), ("min_leaf", 5, 100, "int"), ("l2", 1e-3, 1e2, "log"), ("tau", 0.0, 1.0, "lin")],
}
# untuned reference settings: the values used in Labs 8 and 10 for RBF and LVQ, common defaults for the others
DEFAULTS = {
    "RBF": dict(n_centers=40, width=1.0, ridge=1e-3, tau=0.0, meta=1.0),
    "LVQ": dict(per_class=2, lr=0.1, decay=0.95, tau=0.0, meta=1.0),
    "MLP": dict(hidden=32, lr=1e-3, l2=1e-4, tau=0.0),
    "MLP-FB": dict(hidden=32, lr=1e-3, l2=1e-4, tau=0.0, steps=3),
    "ANFIS": dict(n_rules=5, n_inputs=8, ridge=1.0, tau=0.0),
    "SVM": dict(C=1.0, gamma=1 / 47, tau=1.0, meta=1.0),                                              # the Phase 1 settings
    "HGB": dict(lr=0.05, iters=200, leaves=31, min_leaf=20, l2=1.0, tau=1.0),                         # the Phase 1 settings
}


def decode(name, u):
    """Unit-cube position -> hyperparameters."""
    out = {}
    for (key, lo, hi, kind), v in zip(SPACES[name], np.clip(u, 0, 1)):
        if kind == "log": out[key] = float(np.exp(np.log(lo) + v * (np.log(hi) - np.log(lo))))
        elif kind == "int": out[key] = int(round(lo + v * (hi - lo)))
        else: out[key] = float(lo + v * (hi - lo))
    return out


def build(name, params, meta_cols, seed=42):
    """Create an unfitted model. `meta_cols` are the sex and location columns of the feature table."""
    p = dict(params); meta = p.pop("meta", None)
    if name == "RBF": return ScaledColumns(RBFNet(**p, seed=seed), meta_cols, meta)
    if name == "LVQ": return ScaledColumns(LVQ(**p, init="random" if params == DEFAULTS["LVQ"] else "kmeans", seed=seed), meta_cols, meta)
    if name == "ANFIS": return ANFIS(**p, seed=seed)
    if name == "SVM": return ScaledColumns(SVMRef(**p, seed=seed), meta_cols, meta)
    if name == "HGB": return BoostRef(**p, seed=seed)
    return MLP(**p, seed=seed)


class CVObjective:
    """Mean macro-F1 over lesion-grouped, stratified folds of the training set."""

    def __init__(self, name, X, y, groups, meta_cols, folds=3, seed=0):
        self.name, self.X, self.y, self.meta_cols, self.seed = name, X, y, meta_cols, seed
        self.folds = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, groups))

    def score(self, params):
        out = []
        for tr, va in self.folds:
            m = build(self.name, params, self.meta_cols).fit(self.X[tr], self.y[tr])
            out.append(f1_score(self.y[va], m.predict(self.X[va]), average="macro"))
        return float(np.mean(out))

    def __call__(self, u):
        return self.score(decode(self.name, u))


# ------------------------------------------------------------------ optimisers
class _BudgetSpent(Exception):
    pass


class Budget:
    """Counts evaluations, remembers the best point and the best-so-far curve, and stops the run when the budget is used."""

    def __init__(self, f, n):
        self.f, self.n, self.history, self.values, self.best_f, self.best_u = f, n, [], [], -np.inf, None

    def __call__(self, u):
        if len(self.history) >= self.n: raise _BudgetSpent
        v = self.f(u); self.values.append(v)
        if v > self.best_f: self.best_f, self.best_u = v, np.array(u)
        self.history.append(self.best_f)
        return v

    @property
    def frac(self):
        return len(self.history) / self.n


def _random(f, d, pop, r):
    while True: f(r.random(d))


def _ga(f, d, pop, r):
    """Real-coded GA: tournament of 3, BLX-0.3 crossover, Gaussian mutation, two elites kept (not re-evaluated)."""
    P = r.random((pop, d)); F = np.array([f(x) for x in P])
    while True:
        o = np.argsort(F)[::-1][:2]; child = []
        while len(child) < pop - 2:
            a, b = (P[max(r.choice(pop, 3, replace=False), key=lambda i: F[i])] for _ in range(2))
            lo, hi = np.minimum(a, b), np.maximum(a, b); span = 0.3 * (hi - lo)
            c = r.uniform(lo - span, hi + span) + (r.random(d) < 0.25) * r.normal(0, 0.12, d)
            child.append(np.clip(c, 0, 1))
        G = np.array([f(x) for x in child]); P, F = np.vstack([P[o], child]), np.concatenate([F[o], G])


def _pso(f, d, pop, r):
    """Global-best PSO, inertia 0.9 -> 0.4."""
    X, V = r.random((pop, d)), r.uniform(-0.2, 0.2, (pop, d)); pf = np.array([f(x) for x in X]); pb = X.copy()
    while True:
        for i in range(pop):
            w = 0.9 - 0.5 * f.frac; g = pb[pf.argmax()]
            V[i] = np.clip(w * V[i] + 1.5 * r.random(d) * (pb[i] - X[i]) + 1.5 * r.random(d) * (g - X[i]), -0.3, 0.3)
            X[i] = np.clip(X[i] + V[i], 0, 1); v = f(X[i])
            if v > pf[i]: pf[i], pb[i] = v, X[i].copy()


def _de(f, d, pop, r):
    """DE/rand/1/bin with F = 0.6 and CR = 0.9."""
    X = r.random((pop, d)); F = np.array([f(x) for x in X])
    while True:
        for i in range(pop):
            a, b, c = X[r.choice([j for j in range(pop) if j != i], 3, replace=False)]
            cross = r.random(d) < 0.9; cross[r.integers(d)] = True
            u = np.where(cross, np.clip(a + 0.6 * (b - c), 0, 1), X[i]); v = f(u)
            if v >= F[i]: X[i], F[i] = u, v


def _gwo(f, d, pop, r):
    """Grey wolf optimiser: wolves move towards the three best solutions; the step size shrinks from 2 to 0."""
    X = r.random((pop, d)); F = np.array([f(x) for x in X]); o = np.argsort(F)[::-1][:3]; L, LF = X[o].copy(), F[o].copy()
    while True:
        a = 2 * (1 - f.frac); new = []
        for i in range(pop):
            A, C = a * (2 * r.random((3, d)) - 1), 2 * r.random((3, d))
            new.append(np.clip((L - A * np.abs(C * L - X[i])).mean(0), 0, 1))
        X = np.array(new); F = np.array([f(x) for x in X])
        P, PF = np.vstack([L, X]), np.concatenate([LF, F]); o = np.argsort(-PF, kind="stable")[:3]; L, LF = P[o].copy(), PF[o].copy()


OPTIMISERS = {"Random search": _random, "GA": _ga, "PSO": _pso, "DE": _de, "GWO": _gwo}


def optimise(algorithm, f, d, budget=120, pop=10, seed=0):
    """Run one optimiser. Returns the Budget object: best_u, best_f, history (best so far), values."""
    b = Budget(f, budget)
    try: OPTIMISERS[algorithm](b, d, pop, np.random.default_rng(seed))
    except _BudgetSpent: pass
    return b
