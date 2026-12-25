"""Unit tests of the Phase 2 building blocks (small synthetic problems, a few seconds)."""
import numpy as np
import pytest
from scipy.optimize import approx_fprime
from sklearn.metrics import adjusted_rand_score, f1_score
from ham10000.clustering import SOM, FuzzyCMeans, compare_all, dbscan_assign, majority_map
from ham10000.neural import ANFIS, LVQ, MLP, RBFNet, sample_weights
from ham10000.tuning import DEFAULTS, OPTIMISERS, SPACES, CVObjective, build, decode, optimise


def blobs(n=60, k=3, d=6, gap=4.0, seed=0):
    r = np.random.default_rng(seed); C = r.normal(size=(k, d)) * gap; y = np.repeat(np.arange(k), n)
    X = (C[y] + r.normal(size=(n * k, d))).astype(np.float32); p = r.permutation(len(y)); return X[p], y[p]


def xor(n=400, seed=0):
    r = np.random.default_rng(seed); X = r.uniform(-1, 1, (n, 2)).astype(np.float32)
    return X, ((X[:, 0] > 0) ^ (X[:, 1] > 0)).astype(int)


# ---------------- models ----------------
@pytest.mark.parametrize("model", [RBFNet(12, n_classes=3), LVQ(2, n_classes=3), MLP(16, 1e-2, n_classes=3), MLP(16, 1e-2, steps=3, n_classes=3),
                                   ANFIS(3, 6, n_classes=3)], ids=["rbf", "lvq", "mlp", "mlp-feedback", "anfis"])
def test_every_model_learns_separable_blobs(model):
    X, y = blobs(); model.fit(X[:120], y[:120]); S = model.decision_function(X[120:])
    assert S.shape == (60, 3) and np.isfinite(S).all()
    assert (model.predict(X[120:]) == y[120:]).mean() > 0.95


@pytest.mark.parametrize("model", [RBFNet(30, n_classes=2), LVQ(6, init="kmeans", n_classes=2), MLP(16, 2e-2, epochs=150, n_classes=2),
                                   MLP(16, 2e-2, steps=3, epochs=150, n_classes=2), ANFIS(6, 2, epochs=60, n_classes=2)],
                         ids=["rbf", "lvq", "mlp", "mlp-feedback", "anfis"])
def test_every_model_solves_a_nonlinear_problem(model):
    X, y = xor(); assert (model.fit(X[:300], y[:300]).predict(X[300:]) == y[300:]).mean() > 0.85      # a linear model gets about 0.5


@pytest.mark.parametrize("steps", [1, 2, 4])
def test_mlp_gradient_matches_finite_differences(steps):
    r = np.random.default_rng(0); X, y = r.normal(size=(12, 4)), r.integers(0, 3, 12); w = sample_weights(y, 1.0, 3)
    net = MLP(5, l2=1e-2, steps=steps, n_classes=3); net._init(4, np.float64); _, grads = net.loss_and_grads(X, y, w)
    for a, g in zip(net.params, grads):
        def f(v, a=a):
            old = a.copy(); a[...] = v.reshape(a.shape); out = net.loss_and_grads(X, y, w)[0]; a[...] = old; return out
        assert np.allclose(approx_fprime(a.ravel().copy(), f, 1e-6), g.ravel(), atol=1e-5)


def test_anfis_premise_gradient_matches_finite_differences():
    X, y = blobs(20, 3, 4, 1.0); X = X.astype(np.float64); net = ANFIS(3, 4, epochs=1, n_classes=3).fit(X, y)
    X = X[:, net.inputs_]; T, w = np.eye(3)[y], sample_weights(y, 1.0, 3); _, grads = net.loss_and_grads(X, T, w)
    for a, g in zip([net.C, net.logS], grads):
        def f(v, a=a):
            old = a.copy(); a[...] = v.reshape(a.shape); out = net.loss_and_grads(X, T, w)[0]; a[...] = old; return out
        assert np.allclose(approx_fprime(a.ravel().copy(), f, 1e-6), g.ravel(), atol=1e-5)


def test_anfis_rule_strengths_sum_to_one():
    X, y = blobs(); net = ANFIS(4, 6, n_classes=3).fit(X, y); G, _ = net.firing(X[:, net.inputs_].astype(float))
    assert np.allclose(G.sum(1), 1) and (G >= 0).all()


def test_sample_weights_balance_the_classes():
    y = np.array([0] * 90 + [1] * 10); w = sample_weights(y, 1.0, 2)
    assert np.isclose(w[y == 0].sum(), w[y == 1].sum()) and np.isclose(w.mean(), 1) and np.allclose(sample_weights(y, 0.0, 2), 1)


def test_lvq_score_agrees_with_nearest_prototype():
    X, y = blobs(gap=1.0); m = LVQ(3, n_classes=3).fit(X, y)
    near = m.L_[((X[:, None] - m.P_[None]) ** 2).sum(2).argmin(1)]
    assert (m.predict(X) == near).all()


def test_lvq_stays_bounded_with_a_large_constant_learning_rate():
    """Regression: overlapping, imbalanced classes with lr = 0.5 and no decay used to push the prototypes to infinity."""
    r = np.random.default_rng(0); X = r.normal(size=(600, 8)).astype(np.float32); y = r.choice(3, 600, p=[.8, .15, .05])
    m = LVQ(1, lr=0.5, decay=1.0, tau=1.0, init="kmeans", n_classes=3).fit(X, y)
    assert np.isfinite(m.decision_function(X)).all() and (m.P_ >= X.min(0)).all() and (m.P_ <= X.max(0)).all()


# ---------------- tuning ----------------
@pytest.mark.parametrize("name", list(OPTIMISERS))
def test_optimiser_uses_the_exact_budget_and_finds_a_good_point(name):
    target = np.array([.3, .7, .5]); calls = []
    def f(u):
        calls.append(np.array(u)); assert (u >= 0).all() and (u <= 1).all(); return -((u - target) ** 2).sum()
    b = optimise(name, f, 3, budget=150, pop=10, seed=1)
    assert len(calls) == len(b.history) == 150 and np.all(np.diff(b.history) >= 0) and b.best_f == b.history[-1]
    assert np.isclose(b.best_f, f(b.best_u)) and b.best_f > -0.03


def test_decode_respects_the_bounds_and_defaults_are_inside():
    for name, space in SPACES.items():
        lo, hi = decode(name, np.zeros(len(space))), decode(name, np.ones(len(space)))
        for key, a, b, _ in space:
            assert np.isclose(lo[key], a) and np.isclose(hi[key], b) and a <= DEFAULTS[name][key] <= b


def test_objective_never_splits_a_lesion():
    X, y = blobs(); g = np.arange(len(y)) // 2; obj = CVObjective("RBF", X, y, g, meta_cols=[4, 5])
    for tr, va in obj.folds: assert set(g[tr]).isdisjoint(g[va])
    assert 0 <= obj.score(dict(DEFAULTS["RBF"], n_centers=10)) <= 1


def test_metadata_weight_zero_ignores_those_columns():
    X, y = blobs(); m = build("RBF", dict(DEFAULTS["RBF"], n_centers=10, meta=0.0), [4, 5]).fit(X, y); Z = X.copy(); Z[:, 4:] += 100
    assert np.allclose(m.decision_function(X), m.decision_function(Z))


# ---------------- clustering ----------------
def test_fuzzy_cmeans_memberships_and_recovery():
    X, y = blobs(gap=5.0); fc = FuzzyCMeans(3, 1.5).fit(X)
    assert np.allclose(fc.U_.sum(1), 1) and 1 / 3 <= fc.fpc_ <= 1 and adjusted_rand_score(y, fc.labels_) > 0.9
    assert FuzzyCMeans(3, 3.0).fit(X).fpc_ < fc.fpc_                 # a larger m gives a fuzzier partition


def test_som_organises_and_recovers_blobs():
    X, y = blobs(gap=5.0); som = SOM(6, 6, epochs=20, sigma=(3.0, 0.5)).fit(X)
    # epoch 0 is measured on the initial random samples, before the map is ordered, so epoch 1 is the baseline
    assert som.qe_curve_[-1] < 0.5 * som.qe_curve_[1] and som.u_matrix().shape == (6, 6) and 0 <= som.topographic_error(X) <= 1
    b = som.predict(X); mp = majority_map(b, y); assert np.mean([mp[i] == t for i, t in zip(b, y)]) > 0.95


def test_dbscan_assignment_marks_far_points_as_noise():
    X = np.array([[0., 0.], [0.1, 0.], [5., 5.], [5.1, 5.]]); lab = np.array([0, 0, 1, 1])
    assert dbscan_assign(X, lab, np.arange(4), 0.5, np.array([[0.05, 0.], [5.05, 5.], [50., 50.]])).tolist() == [0, 1, -1]


def test_compare_all_covers_the_five_required_methods():
    X, y = blobs(80, 3, 5, 5.0); X = X.astype(float); tab, det = compare_all(X[:180], y[:180], X[180:], y[180:], k=3, som_grid=(5, 5), som_epochs=15)
    assert {"Agglomerative", "K-means", "Fuzzy c-means", "SOM", "DBSCAN"} == set(tab["Method"])
    assert tab.loc[tab["Setting"].str.startswith("ward"), "ARI"].iloc[0] > 0.9 and tab["Purity"].between(0, 1).all()


def test_lesion_bootstrap_ranges_and_lead():
    from sklearn.metrics import f1_score
    from ham10000.phase2 import lesion_bootstrap
    r = np.random.default_rng(0); y = r.integers(0, 7, 600); groups = np.repeat(np.arange(300), 2)
    good, bad = np.where(r.random(600) < 0.8, y, 0), np.where(r.random(600) < 0.3, y, 0)
    B = lesion_bootstrap(y, {"good": good, "bad": bad, "same": good}, groups, "good", n=200).set_index("Model")
    assert np.isclose(B.loc["bad", "Test F1"], f1_score(y, bad, average="macro")) and (B["Low"] < B["Test F1"]).all() and (B["Test F1"] < B["High"]).all()
    assert B.loc["bad", "Reference better %"] == 100 and B.loc["same", "Lead high"] == 0


@pytest.mark.parametrize("name", ["SVM", "HGB"])
def test_reference_models_share_the_interface(name):
    X, y = blobs(); m = build(name, DEFAULTS[name], [0]).fit(X, y); S = m.decision_function(X)
    assert len(S) == len(X) and f1_score(y, m.predict(X), average="macro") > 0.95


def test_paper_statistics():
    import importlib.util
    from pathlib import Path
    s = importlib.util.spec_from_file_location("ev", Path(__file__).resolve().parents[1] / "scripts" / "13_paper_evaluation.py"); ev = importlib.util.module_from_spec(s); s.loader.exec_module(ev)
    assert np.allclose(ev.holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])          # worked example
    assert ev.a12([2, 3], [1, 1]) == 1 and ev.a12([1, 1], [1, 1]) == 0.5 and ev.a12([1, 2], [1, 3]) == 0.375


def test_mirrored_search_flips_every_axis():
    seen = []; b = optimise("GWO", lambda u: (seen.append(1 - u), -((1 - u - 0.3) ** 2).sum())[1], 3, 60, 10, 0)
    assert np.abs(1 - b.best_u - 0.3).max() < 0.15 and len(seen) == 60
