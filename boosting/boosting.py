from __future__ import annotations

from collections import defaultdict
from typing import Iterable
import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm


def _is_numeric_column(col: np.ndarray) -> bool:
    try:
        np.asarray(col, dtype=float)
        return True
    except (TypeError, ValueError):
        return False


class TargetMeanEncoder:
    def __init__(self, cat_features: Iterable[int] | None = None, smoothing: float = 10.0):
        self.cat_features = None if cat_features is None else list(cat_features)
        self.smoothing = float(smoothing)
        self.mappings_: dict[int, dict[object, float]] = {}
        self.global_mean_: float = 0.5
        self.fitted_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TargetMeanEncoder":
        X = np.asarray(X, dtype=object)
        if self.cat_features is None:
            self.cat_features = [j for j in range(X.shape[1]) if not _is_numeric_column(X[:, j])]
        y01 = (np.asarray(y) == 1).astype(float)
        self.global_mean_ = float(y01.mean()) if len(y01) else 0.5
        self.mappings_ = {}
        for j in self.cat_features:
            values = X[:, j]
            mapping: dict[object, float] = {}
            for value in np.unique(values):
                mask = values == value
                cnt = int(mask.sum())
                mean = float(y01[mask].mean()) if cnt else self.global_mean_
                mapping[value] = float((cnt * mean + self.smoothing * self.global_mean_) / (cnt + self.smoothing))
            self.mappings_[j] = mapping
        self.fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("TargetMeanEncoder is not fitted")
        X_obj = np.asarray(X, dtype=object)
        X_new = X_obj.copy()
        for j in self.cat_features or []:
            mapping = self.mappings_.get(j, {})
            X_new[:, j] = np.array([mapping.get(v, self.global_mean_) for v in X_obj[:, j]], dtype=float)
        return X_new.astype(np.float32)

    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        return self.fit(X, y).transform(X)


class Quantizer:
    def __init__(self, quantization_type: str | None = None, nbins: int = 255, random_state: int | None = None):
        self.quantization_type = quantization_type
        self.nbins = int(nbins)
        self.random_state = random_state
        self.borders_: list[np.ndarray] = []
        self.fitted_: bool = False

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "Quantizer":
        X = np.asarray(X, dtype=float)
        self.borders_ = []
        if self.quantization_type is None:
            self.fitted_ = True
            return self
        qtype = self.quantization_type.lower()
        for j in range(X.shape[1]):
            col = X[:, j]
            finite = col[np.isfinite(col)]
            if finite.size == 0:
                self.borders_.append(np.array([], dtype=float))
                continue
            if qtype == "uniform":
                mn, mx = float(np.min(finite)), float(np.max(finite))
                borders = np.array([], dtype=float) if mn == mx else np.linspace(mn, mx, self.nbins + 1)[1:-1]
            elif qtype == "quantile":
                qs = np.linspace(0, 1, self.nbins + 1)[1:-1]
                borders = np.unique(np.quantile(finite, qs))
            elif qtype in {"piecewise", "min_entropy"}:
                if y is None or len(np.unique(finite)) <= 1:
                    qs = np.linspace(0, 1, self.nbins + 1)[1:-1]
                    borders = np.unique(np.quantile(finite, qs))
                else:
                    max_leaf_nodes = max(2, min(self.nbins, int(len(np.unique(finite)))))
                    tree = DecisionTreeRegressor(
                        max_leaf_nodes=max_leaf_nodes,
                        min_samples_leaf=max(20, len(col) // 500),
                        random_state=self.random_state,
                    )
                    tree.fit(col.reshape(-1, 1), (np.asarray(y) == 1).astype(float))
                    borders = tree.tree_.threshold[tree.tree_.threshold != -2]
                    borders = np.unique(borders[np.isfinite(borders)])
            else:
                raise ValueError(f"Unknown quantization_type={self.quantization_type!r}")
            self.borders_.append(np.asarray(borders, dtype=float))
        self.fitted_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("Quantizer is not fitted")
        X = np.asarray(X, dtype=float)
        if self.quantization_type is None:
            return X.astype(np.float32, copy=False)
        X_new = np.empty_like(X, dtype=np.float32)
        for j, borders in enumerate(self.borders_):
            X_new[:, j] = np.digitize(X[:, j], borders, right=False)
        return X_new

    def fit_transform(self, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
        return self.fit(X, y).transform(X)


class Boosting(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = None,
        cat_features: Iterable[int] | None = None,
        cat_smoothing: float = 10.0,
        bootstrap_type: str | None = None,
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        rsm: float = 1.0,
        quantization_type: str | None = None,
        nbins: int = 255,
        goss: bool = False,
        goss_k: float = 0.2,
        loss: str = "BCE",
        focal_gamma: float = 2.0,
        dart: bool = False,
        dropout_rate: float = 0.05,
        l2: float | None = 0.0,
    ):
        super().__init__()
        self.base_model_class = base_model_class
        self.base_model_params = {} if base_model_params is None else base_model_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.cat_features = None if cat_features is None else list(cat_features)
        self.cat_smoothing = cat_smoothing
        self.bootstrap_type = bootstrap_type
        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.rsm = rsm
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.goss = goss
        self.goss_k = goss_k
        self.loss = loss
        self.focal_gamma = focal_gamma
        self.dart = dart
        self.dropout_rate = dropout_rate
        self.l2 = l2
        self.models: list = []
        self.gammas: list[float] = []
        self.features_: list[np.ndarray] = []
        self.history = defaultdict(list)
        self.classes_ = np.array([-1, 1])
        self.encoder_: TargetMeanEncoder | None = None
        self.quantizer_: Quantizer | None = None
        self.best_iteration_: int | None = None
        self.best_score_: float | None = None
        self._rng = np.random.default_rng(random_state)
        self._train_predictions: np.ndarray | None = None
        self._n_features_in_: int | None = None
        self._set_loss_functions()

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        out = np.empty_like(x, dtype=float)
        pos = x >= 0
        out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
        exp_x = np.exp(x[~pos])
        out[~pos] = exp_x / (1.0 + exp_x)
        return out

    def _set_loss_functions(self) -> None:
        eps = 1e-12
        if str(self.loss).upper() == "BCE":
            self.loss_fn = lambda y, z: np.logaddexp(0, -np.asarray(y) * np.asarray(z)).mean()
            self.grad_fn = lambda y, z: -np.asarray(y) * self._sigmoid(-np.asarray(y) * np.asarray(z))
        elif str(self.loss).upper() in {"FOCAL", "FOCALLOSS"}:
            gamma = float(self.focal_gamma)
            def focal_loss(y, z):
                p = np.clip(self._sigmoid(np.asarray(y) * np.asarray(z)), eps, 1 - eps)
                return (-(1 - p) ** gamma * np.log(p)).mean()
            def focal_grad(y, z):
                y_arr = np.asarray(y)
                p = np.clip(self._sigmoid(y_arr * np.asarray(z)), eps, 1 - eps)
                q = 1 - p
                return y_arr * (gamma * p * (q ** gamma) * np.log(p) - q ** (gamma + 1))
            self.loss_fn = focal_loss
            self.grad_fn = focal_grad
        else:
            raise ValueError("loss must be 'BCE' or 'Focal'")
        self.hess_fn = lambda y, z: np.clip(
            self._sigmoid(np.asarray(y) * np.asarray(z)) * self._sigmoid(-np.asarray(y) * np.asarray(z)), 1e-8, None
        )

    def _prepare_fit_data(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        self._n_features_in_ = np.asarray(X).shape[1]
        needs_encoding = self.cat_features is not None or np.asarray(X).dtype == object
        if needs_encoding:
            self.encoder_ = TargetMeanEncoder(self.cat_features, smoothing=self.cat_smoothing)
            X_prepared = self.encoder_.fit_transform(X, y)
        else:
            self.encoder_ = None
            X_prepared = np.asarray(X, dtype=np.float32)
        self.quantizer_ = Quantizer(self.quantization_type, self.nbins, self.random_state)
        return self.quantizer_.fit_transform(X_prepared, y).astype(np.float32, copy=False)

    def _prepare_predict_data(self, X: np.ndarray) -> np.ndarray:
        X_prepared = self.encoder_.transform(X) if self.encoder_ is not None else np.asarray(X, dtype=np.float32)
        if self.quantizer_ is not None:
            X_prepared = self.quantizer_.transform(X_prepared)
        return X_prepared.astype(np.float32, copy=False)

    def _new_base_model(self):
        params = dict(self.base_model_params)
        if "random_state" in inspect.signature(self.base_model_class).parameters and "random_state" not in params:
            params["random_state"] = None if self.random_state is None else int(self._rng.integers(0, 2**31 - 1))
        return self.base_model_class(**params)

    def _sample_rows(self, antigrad: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        n = antigrad.shape[0]
        idx = np.arange(n)
        weights = None
        if self.goss:
            k = max(1, min(n, int(np.ceil(np.clip(self.goss_k, 0, 1) * n))))
            large_idx = np.argpartition(-np.abs(antigrad), k - 1)[:k]
            small_idx = np.setdiff1d(idx, large_idx, assume_unique=False)
            keep_prob = float(np.clip(self.subsample, 1e-6, 1.0))
            keep_small = small_idx[self._rng.random(len(small_idx)) < keep_prob]
            idx = np.concatenate([large_idx, keep_small])
            weights = np.ones(len(idx), dtype=float)
            if len(keep_small):
                weights[len(large_idx):] *= len(small_idx) / len(keep_small)
            return idx, weights
        btype = None if self.bootstrap_type is None else str(self.bootstrap_type).lower()
        if btype in {None, "none"}:
            return idx, weights
        if btype == "bernoulli":
            keep_prob = float(np.clip(self.subsample, 1e-6, 1.0))
            mask = self._rng.random(n) < keep_prob
            if not np.any(mask):
                mask[int(self._rng.integers(0, n))] = True
            return np.where(mask)[0], weights
        if btype == "bayesian":
            u = np.clip(self._rng.random(n), 1e-12, 1.0)
            weights = (-np.log(u)) ** float(self.bagging_temperature)
            return idx, weights
        raise ValueError("bootstrap_type must be None, 'Bernoulli' or 'Bayesian'")

    def _sample_features(self, n_features: int) -> np.ndarray:
        rsm = float(np.clip(self.rsm, 1e-6, 1.0))
        k = max(1, int(np.ceil(rsm * n_features)))
        if k == n_features:
            return np.arange(n_features)
        return np.sort(self._rng.choice(n_features, size=k, replace=False))

    def _raw_predict_prepared(self, X: np.ndarray, upto: int | None = None, ignore_mask: np.ndarray | None = None) -> np.ndarray:
        upto = len(self.models) if upto is None else min(upto, len(self.models))
        pred = np.zeros(X.shape[0], dtype=float)
        for i in range(upto):
            if ignore_mask is not None and ignore_mask[i]:
                continue
            pred += self.learning_rate * self.gammas[i] * self.models[i].predict(X[:, self.features_[i]])
        return pred

    def partial_fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if self._train_predictions is None:
            self._train_predictions = np.zeros(X.shape[0], dtype=float)
        current_predictions = self._train_predictions
        drop_mask = None
        if self.dart and len(self.models) > 0:
            drop_mask = self._rng.random(len(self.models)) < float(np.clip(self.dropout_rate, 0, 1))
            if not np.any(drop_mask):
                drop_mask[int(self._rng.integers(0, len(self.models)))] = True
            current_predictions = self._raw_predict_prepared(X, ignore_mask=drop_mask)
        antigrad = -self.grad_fn(y, current_predictions)
        rows, weights = self._sample_rows(antigrad)
        features = self._sample_features(X.shape[1])
        model = self._new_base_model()
        if weights is None:
            model.fit(X[rows][:, features], antigrad[rows])
        else:
            model.fit(X[rows][:, features], antigrad[rows], sample_weight=weights)
        new_predictions = model.predict(X[:, features])
        gamma = self._find_optimal_gamma(y, self._train_predictions, new_predictions)
        if self.dart and len(self.models) > 0 and drop_mask is not None:
            k = int(drop_mask.sum())
            for i, dropped in enumerate(drop_mask):
                if dropped:
                    self.gammas[i] *= k / (k + 1)
            gamma /= (k + 1)
            self._train_predictions = self._raw_predict_prepared(X)
        self.models.append(model)
        self.gammas.append(float(gamma))
        self.features_.append(features)
        self._train_predictions += self.learning_rate * float(gamma) * new_predictions

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, eval_set: tuple[np.ndarray, np.ndarray] | None = None,
            use_best_model: bool = False) -> "Boosting":
        self._set_loss_functions()
        self._rng = np.random.default_rng(self.random_state)
        self.models, self.gammas, self.features_ = [], [], []
        self.history = defaultdict(list)
        y_train = np.asarray(y_train)
        self.classes_ = np.unique(y_train)
        X_train_prepared = self._prepare_fit_data(X_train, y_train)
        self._train_predictions = np.zeros(X_train_prepared.shape[0], dtype=float)
        if eval_set is not None:
            X_valid_raw, y_valid = eval_set
            y_valid = np.asarray(y_valid)
            X_valid_prepared = self._prepare_predict_data(X_valid_raw)
        else:
            X_valid_prepared = y_valid = None
        metric = self.eval_metric or ("valid_roc_auc" if eval_set is not None else "train_loss")
        minimize = "loss" in metric.lower()
        best_score = np.inf if minimize else -np.inf
        best_iter = -1
        stale = 0
        iterator = range(int(self.n_estimators))
        if self.verbose:
            iterator = tqdm(iterator)
        for _ in iterator:
            self.partial_fit(X_train_prepared, y_train)
            train_pred = self._train_predictions
            self.history["train_loss"].append(float(self.loss_fn(y_train, train_pred)))
            self.history["train_roc_auc"].append(float(roc_auc_score(y_train == 1, self._sigmoid(train_pred))))
            if eval_set is not None:
                valid_pred = self._raw_predict_prepared(X_valid_prepared)
                self.history["valid_loss"].append(float(self.loss_fn(y_valid, valid_pred)))
                self.history["valid_roc_auc"].append(float(roc_auc_score(y_valid == 1, self._sigmoid(valid_pred))))
            current = self.history[metric][-1]
            improved = current < best_score - 1e-12 if minimize else current > best_score + 1e-12
            if improved:
                best_score, best_iter, stale = float(current), len(self.models) - 1, 0
            else:
                stale += 1
            if self.early_stopping_rounds and stale >= int(self.early_stopping_rounds):
                break
        self.best_iteration_ = None if best_iter < 0 else best_iter
        self.best_score_ = None if best_iter < 0 else best_score
        if use_best_model and best_iter >= 0:
            keep = best_iter + 1
            self.models = self.models[:keep]
            self.gammas = self.gammas[:keep]
            self.features_ = self.features_[:keep]
            self._train_predictions = self._raw_predict_prepared(X_train_prepared)
        for key in list(self.history.keys()):
            self.history[key] = np.asarray(self.history[key], dtype=float)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return self._raw_predict_prepared(self._prepare_predict_data(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p1 = self._sigmoid(self.decision_function(X))
        return np.vstack([1 - p1, p1]).T

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.where(self.predict_proba(X)[:, 1] >= 0.5, 1, -1)

    def _find_optimal_gamma(self, y: np.ndarray, old_predictions: np.ndarray, new_predictions: np.ndarray) -> float:
        gammas = np.linspace(0.0, 1.0, 31)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]
        return float(gammas[int(np.argmin(losses))])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(roc_auc_score(np.asarray(y) == 1, self.predict_proba(X)[:, 1]))

    def plot_history(self, keys: str | Iterable[str]):
        import matplotlib.pyplot as plt
        if isinstance(keys, str):
            keys = [keys]
        for key in keys:
            if key not in self.history:
                raise KeyError(f"No key {key!r} in history. Available: {list(self.history)}")
            plt.plot(self.history[key], label=key)
        plt.xlabel("iteration")
        plt.ylabel("metric")
        plt.legend()
        plt.grid(True)
        return plt.gca()

    def get_feature_importance(self, X: np.ndarray | None = None, y: np.ndarray | None = None,
                               type: str = "split", max_samples: int = 5000) -> np.ndarray:
        if self._n_features_in_ is None:
            raise RuntimeError("Model is not fitted")
        importance = np.zeros(self._n_features_in_, dtype=float)
        kind = type.lower()
        if kind == "split":
            for model, gamma, features in zip(self.models, self.gammas, self.features_):
                if hasattr(model, "feature_importances_"):
                    importance[features] += abs(self.learning_rate * gamma) * np.asarray(model.feature_importances_)
        elif kind == "gain":
            if X is None or y is None:
                for model, gamma, features in zip(self.models, self.gammas, self.features_):
                    if not hasattr(model, "tree_"):
                        continue
                    tree = model.tree_
                    for node, feat_local in enumerate(tree.feature):
                        if feat_local < 0:
                            continue
                        left, right = tree.children_left[node], tree.children_right[node]
                        gain = (tree.impurity[node] * tree.weighted_n_node_samples[node]
                                - tree.impurity[left] * tree.weighted_n_node_samples[left]
                                - tree.impurity[right] * tree.weighted_n_node_samples[right])
                        importance[features[feat_local]] += abs(self.learning_rate * gamma) * max(gain, 0.0)
            else:
                X_prep = self._prepare_predict_data(X)
                y_arr = np.asarray(y)
                if X_prep.shape[0] > max_samples:
                    idx = self._rng.choice(X_prep.shape[0], max_samples, replace=False)
                    X_prep, y_arr = X_prep[idx], y_arr[idx]
                base_loss = float(self.loss_fn(y_arr, self._raw_predict_prepared(X_prep)))
                for j in range(X_prep.shape[1]):
                    X_perm = X_prep.copy()
                    X_perm[:, j] = self._rng.permutation(X_perm[:, j])
                    perm_loss = float(self.loss_fn(y_arr, self._raw_predict_prepared(X_perm)))
                    importance[j] = max(0.0, perm_loss - base_loss)
        else:
            raise ValueError("type must be 'split' or 'gain'")
        total = importance.sum()
        return importance / total if total > 0 else importance


BoostingClassifier = Boosting
