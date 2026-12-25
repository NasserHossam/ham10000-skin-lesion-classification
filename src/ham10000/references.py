"""Two strong scikit-learn classifiers behind the interface of the from-scratch models, so the paper can tune them with the same optimisers and budget."""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import SVC
from .neural import _Classifier, sample_weights


class SVMRef(_Classifier):
    """Support vector machine with a Gaussian kernel; `tau` weights the classes as in the RBF network."""

    def __init__(self, C=1.0, gamma=1 / 47, tau=1.0, seed=42):
        self.tau, self.model = tau, SVC(C=C, gamma=gamma, cache_size=100, decision_function_shape="ovr", random_state=seed)

    def fit(self, X, y):
        self.model.fit(X, y, sample_weight=sample_weights(y, self.tau)); return self

    def decision_function(self, X):
        return self.model.decision_function(X)


class BoostRef(_Classifier):
    """Histogram gradient boosting with depth 6, the final model of Phase 1."""

    def __init__(self, lr=0.05, iters=200, leaves=31, min_leaf=20, l2=1.0, tau=1.0, seed=42):
        self.tau = tau
        self.model = HistGradientBoostingClassifier(learning_rate=lr, max_iter=int(iters), max_leaf_nodes=int(leaves), min_samples_leaf=int(min_leaf),
                                                    l2_regularization=l2, max_depth=6, early_stopping=False, random_state=seed)

    def fit(self, X, y):
        self.model.fit(X, y, sample_weight=sample_weights(y, self.tau)); return self

    def decision_function(self, X):
        return self.model.predict_proba(X)
