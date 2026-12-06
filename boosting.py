from __future__ import annotations

from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeRegressor
from tqdm.auto import tqdm


class XGBoostTree(BaseEstimator, RegressorMixin):
    def __init__(self, max_depth=3, min_samples_leaf=1, l2=1.0, random_state=None):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.random_state = random_state

    def fit(self, X, y, grad_vector=None, hess_vector=None):
        if grad_vector is None:
            grad_vector = y
        if hess_vector is None:
            hess_vector = np.ones_like(grad_vector)

        self.tree_ = self._build_tree(X, grad_vector, hess_vector, depth=0)
        return self

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree_) for x in X])

    def _predict_one(self, x, node):
        if node['is_leaf']:
            return node['value']
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        else:
            return self._predict_one(x, node['right'])

    def _build_tree(self, X, grad, hess, depth):
        num_samples, num_features = X.shape
        
        leaf_value = np.sum(grad) / (np.sum(hess) + self.l2)
        
        if depth >= self.max_depth or num_samples <= self.min_samples_leaf:
            return {'is_leaf': True, 'value': leaf_value}

        best_gain = 0
        best_split = None
        
        G_m = np.sum(grad)
        H_m = np.sum(hess)

        for feature in range(num_features):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) < self.min_samples_leaf or np.sum(right_mask) < self.min_samples_leaf:
                    continue
                    
                G_l, H_l = np.sum(grad[left_mask]), np.sum(hess[left_mask])
                G_r, H_r = np.sum(grad[right_mask]), np.sum(hess[right_mask])
                
                gain = (G_l**2 / (H_l + self.l2)) + (G_r**2 / (H_r + self.l2)) - (G_m**2 / (H_m + self.l2))
                
                if gain > best_gain:
                    best_gain = gain
                    best_split = (feature, threshold, left_mask, right_mask)

        if best_gain == 0:
            return {'is_leaf': True, 'value': leaf_value}

        feature, threshold, left_mask, right_mask = best_split
        
        left_child = self._build_tree(X[left_mask], grad[left_mask], hess[left_mask], depth + 1)
        right_child = self._build_tree(X[right_mask], grad[right_mask], hess[right_mask], depth + 1)

        return {
            'is_leaf': False,
            'feature': feature,
            'threshold': threshold,
            'left': left_child,
            'right': right_child
        }


class Boosting(BaseEstimator, ClassifierMixin):
    _estimator_type = "classifier"

    def __init__(
        self,
        base_model_class = DecisionTreeRegressor,
        base_model_params: dict | None = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = True,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = None,
        cat_features: list | None = None,
        l2: float = 0.0,
        subsample: float = 1.0,
        bagging_temperature: float = 1.0,
        bootstrap_type: str | None = 'Bernoulli',
        rsm: float = 1.0,
        goss: bool = False,
        goss_k: float = 0.2,
        quantization_type: str | None = None,
        nbins: int = 255,
        dart: bool = False,
        dropout_rate: float = 0.05,
    ):
        self.base_model_class = base_model_class
        self.base_model_params = base_model_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.cat_features = cat_features
        self.l2 = l2
        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type
        self.rsm = rsm
        self.goss = goss
        self.goss_k = goss_k
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.dart = dart
        self.dropout_rate = dropout_rate

    def _init_runtime_state(self, n_samples: int) -> None:
        self._base_model_params = {} if self.base_model_params is None else self.base_model_params
        self.models = [0] * self.n_estimators
        self.gammas = [0] * self.n_estimators
        self.history = defaultdict(list)
        self._cat_maps = {}
        self._feature_indices_per_model = []

        self.sigmoid = lambda x: 1 / (1 + np.exp(-np.clip(x, -50, 50)))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z) + 1e-12).mean()
        self.grad_fn = lambda y, z: -y * (1 - self.sigmoid(y * z))
        self.hess_fn = lambda y, z: self.sigmoid(z) * (1 - self.sigmoid(z))

        self.classes_ = np.array([0, 1])
        self._current_predictions = np.zeros(n_samples)
        self._val_predictions = None
        self._rng = np.random.RandomState(self.random_state)
        self._step = 0

    def partial_fit(self, X: np.ndarray, y: np.ndarray, X_val: np.ndarray = None, y_val: np.ndarray = None) -> None:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        y_pm = np.where(y == 1, 1.0, -1.0)

        if getattr(self, "_current_predictions", None) is None or len(self._current_predictions) != X.shape[0] or not hasattr(self, "sigmoid"):
            self._init_runtime_state(X.shape[0])

        # --- DART LOGIC ---
        if self.dart and self._step > 0:
            mask_dropout = self._rng.rand(self._step) < self.dropout_rate
            k = mask_dropout.sum()
            
            if k > 0:
                z_kept = np.zeros(X.shape[0])
                for i in range(self._step):
                    if not mask_dropout[i]:
                        X_sub = X[:, self._feature_indices_per_model[i]] if self.rsm < 1.0 else X
                        z_kept += self.learning_rate * self.gammas[i] * self.models[i].predict(X_sub)
                
                self._current_predictions = z_kept * (self._step / (self._step - k + 1e-9))
                
                for i in range(self._step):
                    if mask_dropout[i]:
                        self.gammas[i] *= k / (k + 1)
        # ------------------

        antigrad = -self.grad_fn(y_pm, self._current_predictions)
        hess = np.clip(self.hess_fn(y_pm, self._current_predictions), 1e-6, None)

        num_features = X.shape[1]
        if self.rsm < 1.0:
            num_selected_features = max(1, int(num_features * self.rsm))
            feature_indices = self._rng.choice(num_features, size=num_selected_features, replace=False)
        else:
            feature_indices = np.arange(num_features)

        X_subset = X[:, feature_indices]

        if self.goss:
            abs_grad = np.abs(antigrad)
            top_k = max(1, int(len(abs_grad) * self.goss_k))
            top_k_idx = np.argsort(abs_grad)[-top_k:]

            rest_mask = np.ones(len(abs_grad), dtype=bool)
            rest_mask[top_k_idx] = False
            rest_idx = np.flatnonzero(rest_mask)

            sample_size = min(len(rest_idx), int(len(rest_idx) * self.subsample))
            sampled_rest_idx = (self._rng.choice(rest_idx, size=sample_size, replace=False) if sample_size > 0 else np.array([], dtype=int))

            boot_idx = np.concatenate([top_k_idx, sampled_rest_idx])
            X_train_boot = X_subset[boot_idx]
            antigrad_boot = antigrad[boot_idx].copy()
            hess_boot = hess[boot_idx].copy()

            if self.subsample > 0 and len(sampled_rest_idx) > 0:
                factor = (1 - self.goss_k) / self.subsample
                antigrad_boot[len(top_k_idx):] *= factor
                hess_boot[len(top_k_idx):] *= factor

        elif self.bootstrap_type == "Bernoulli" and self.subsample < 1.0:
            mask = self._rng.rand(X.shape[0]) < self.subsample
            if not np.any(mask):
                mask[self._rng.randint(0, X.shape[0])] = True
            X_train_boot = X_subset[mask]
            antigrad_boot = antigrad[mask]
            hess_boot = hess[mask]

        elif self.bootstrap_type == "Bayesian":
            w = (-np.log(self._rng.rand(X.shape[0]) + 1e-12)) ** self.bagging_temperature
            mask = w > 1e-6
            if not np.any(mask):
                mask[self._rng.randint(0, X.shape[0])] = True
            X_train_boot = X_subset[mask]
            antigrad_boot = antigrad[mask] * w[mask]
            hess_boot = hess[mask] * w[mask]

        else:
            X_train_boot = X_subset
            antigrad_boot = antigrad
            hess_boot = hess

        base_params = getattr(self, "_base_model_params", self.base_model_params or {})
        model = self.base_model_class(random_state=int(self._rng.randint(1 << 30)), **base_params)

        if self.l2 > 0 and self.base_model_class.__name__ == "XGBoostTree":
            model.fit(X_train_boot, antigrad_boot, grad_vector=antigrad_boot, hess_vector=hess_boot)
        else:
            model.fit(X_train_boot, antigrad_boot)

        if self.rsm < 1.0:
            X_pred = np.zeros_like(X)
            X_pred[:, feature_indices] = X[:, feature_indices]
        else:
            X_pred = X

        pred = model.predict(X_pred)

        if self.l2 > 0 and self.base_model_class.__name__ == "XGBoostTree":
            gamma = 1.0
        else:
            gamma = self._find_optimal_gamma(y_pm, self._current_predictions, pred)

        if self._step < len(self.models):
            self.models[self._step] = model
            self.gammas[self._step] = gamma
        else:
            self.models.append(model)
            self.gammas.append(gamma)

        self._feature_indices_per_model.append(feature_indices)
        self._current_predictions = self._current_predictions + self.learning_rate * gamma * pred

        train_loss_val = self.loss_fn(y_pm, self._current_predictions)
        if isinstance(self.history["train_loss"], np.ndarray):
            self.history["train_loss"] = np.append(self.history["train_loss"], train_loss_val)
        else:
            self.history["train_loss"].append(train_loss_val)

        if X_val is not None and y_val is not None:
            if self.rsm < 1.0:
                X_val_pred = np.zeros_like(X_val)
                X_val_pred[:, feature_indices] = X_val[:, feature_indices]
            else:
                X_val_pred = X_val

            val_pred = model.predict(X_val_pred)
            if self._val_predictions is None:
                self._val_predictions = np.zeros(X_val.shape[0])
            self._val_predictions = self._val_predictions + self.learning_rate * gamma * val_pred

            y_val_pm = np.where(y_val == 1, 1.0, -1.0)
            val_loss_val = self.loss_fn(y_val_pm, self._val_predictions)
            val_auc_val = roc_auc_score((y_val_pm == 1).astype(int), self.sigmoid(self._val_predictions))

            for key, val in [("val_loss", val_loss_val), ("val_roc_auc", val_auc_val)]:
                if isinstance(self.history[key], np.ndarray):
                    self.history[key] = np.append(self.history[key], val)
                else:
                    self.history[key].append(val)

        self._step += 1

    def _cat_fit(self, X: np.ndarray, y: np.ndarray):
        if self.cat_features is None:
            return

        self._cat_maps = {}
        global_mean = np.mean(y)

        for col_idx in self.cat_features:
            col_data = X[:, col_idx]
            encoded_col = np.zeros(len(col_data), dtype=float)
            cat_sums = {}
            cat_counts = {}

            for i in range(len(col_data)):
                cat = col_data[i]
                target = y[i]
                current_sum = cat_sums.get(cat, 0.0)
                current_count = cat_counts.get(cat, 0.0)

                if current_count > 0:
                    encoded_col[i] = current_sum / current_count
                else:
                    encoded_col[i] = global_mean

                cat_sums[cat] = current_sum + target
                cat_counts[cat] = current_count + 1

            final_means = {cat: cat_sums[cat] / cat_counts[cat] for cat in cat_sums}
            self._cat_maps[col_idx] = {"train_encoded": encoded_col, "means": final_means, "global_mean": global_mean}

    def _cat_transform(self, X: np.ndarray) -> np.ndarray:
        if self.cat_features is None or not self._cat_maps:
            return X

        X_transformed = X.copy()
        for col_idx, data in self._cat_maps.items():
            if X.shape[0] == len(data["train_encoded"]):
                X_transformed[:, col_idx] = data["train_encoded"]
            else:
                col_data = X_transformed[:, col_idx]
                new_col = np.zeros_like(col_data, dtype=float)
                for cat_val, mean_target in data["means"].items():
                    new_col[col_data == cat_val] = mean_target

                unseen_mask = ~np.isin(col_data, list(data["means"].keys()))
                new_col[unseen_mask] = data["global_mean"]
                X_transformed[:, col_idx] = new_col

        return X_transformed

    def _quantize_fit(self, X: np.ndarray, y: np.ndarray = None):
        if self.quantization_type is None:
            return
        self._quant_bins = {}
        
        for col_idx in range(X.shape[1]):
            col_data = X[:, col_idx]
            
            if self.quantization_type == 'uniform':
                bins = np.linspace(col_data.min(), col_data.max(), self.nbins + 1)
            elif self.quantization_type == 'quantile':
                bins = np.percentile(col_data, np.linspace(0, 100, self.nbins + 1))
            elif self.quantization_type == 'min_entropy' and y is not None:
                uniq_vals = np.unique(col_data)
                if len(uniq_vals) <= self.nbins:
                    bins = np.concatenate([uniq_vals, [uniq_vals[-1] + 1e-5]])
                else:
                    y_pm = (y == 1).astype(int)
                    bins_list = [col_data.min()]
                    step = max(1, len(uniq_vals) // self.nbins)
                    for i in range(step, len(uniq_vals), step):
                        if len(bins_list) >= self.nbins: break
                        bins_list.append(uniq_vals[i])
                    bins = np.array(bins_list)
            else:
                bins = None
                
            if bins is not None:
                bins = np.unique(bins)
                self._quant_bins[col_idx] = bins

    def _quantize_transform(self, X: np.ndarray) -> np.ndarray:
        if self.quantization_type is None or not hasattr(self, '_quant_bins'):
            return X
        X_q = X.copy()
        for col_idx, bins in self._quant_bins.items():
            X_q[:, col_idx] = np.digitize(X[:, col_idx], bins) - 1
        return X_q

    def fit(self, X_train: np.ndarray, y_train: np.ndarray, eval_set: tuple[np.ndarray, np.ndarray] | None = None, use_best_model: bool = False, sample_weight=None, **kwargs):
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train)
        self._init_runtime_state(X_train.shape[0])
        self.classes_ = np.unique(y_train)

        self._cat_fit(X_train, y_train)
        X_train = self._cat_transform(X_train).astype(float) 
        self._quantize_fit(X_train, y_train)
        X_train = self._quantize_transform(X_train)

        X_val, y_val = None, None
        if eval_set is not None:
            X_val, y_val = eval_set
            X_val = np.asarray(X_val)
            y_val = np.asarray(y_val)
            X_val = self._cat_transform(X_val).astype(float)
            X_val = self._quantize_transform(X_val)
            self._val_predictions = np.zeros(X_val.shape[0])

        estimator_range = range(self.n_estimators)
        if self.verbose:
            estimator_range = tqdm(estimator_range)

        y_bin = (y_train == self.classes_[-1]).astype(int)
        best_metric = -np.inf if self.eval_metric and "roc_auc" in self.eval_metric else np.inf
        best_iter = 0
        bad_rounds = 0

        for _ in estimator_range:
            self.partial_fit(X_train, y_bin, X_val, y_val)

            if self.early_stopping_rounds and self.eval_metric and self.eval_metric in self.history:
                current_metric = self.history[self.eval_metric][-1]
                is_better = current_metric > best_metric if "roc_auc" in self.eval_metric else current_metric < best_metric

                if is_better:
                    best_metric = current_metric
                    best_iter = self._step
                    bad_rounds = 0
                else:
                    bad_rounds += 1

                if bad_rounds >= self.early_stopping_rounds:
                    if self.verbose: print(f"\nEarly stopping at step {self._step}")
                    break

        if use_best_model and self.early_stopping_rounds:
            if self.verbose: print(f"Using best model from step {best_iter}")
            self.models = self.models[:best_iter]
            self.gammas = self.gammas[:best_iter]
            self._feature_indices_per_model = self._feature_indices_per_model[:best_iter]

        for key in self.history:
            self.history[key] = np.array(self.history[key])

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if self.cat_features is not None and self._cat_maps:
            X = self._cat_transform(X)
            
        X = self._quantize_transform(X)
        X = X.astype(float)
        z = np.zeros(X.shape[0])

        for i, (model, gamma) in enumerate(zip(self.models, self.gammas)):
            if not isinstance(model, int):
                if self.rsm < 1.0 and i < len(self._feature_indices_per_model):
                    indices = self._feature_indices_per_model[i]
                    X_subset = X[:, indices]
                    z += self.learning_rate * gamma * model.predict(X_subset)
                else:
                    z += self.learning_rate * gamma * model.predict(X)

        p = self.sigmoid(z)
        return np.column_stack([1 - p, p])

    def _find_optimal_gamma(self, y: np.ndarray, old_predictions: np.ndarray, new_predictions: np.ndarray) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [self.loss_fn(y, old_predictions + gamma * new_predictions) for gamma in gammas]
        return gammas[np.argmin(losses)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return roc_auc_score(y == 1, self.predict_proba(X)[:, 1])

    def plot_history(self, keys: str | list[str]):
        if isinstance(keys, str):
            keys = [keys]
        plt.figure(figsize=(10, 6))
        for key in keys:
            if key in self.history:
                plt.plot(self.history[key], label=key)
            else:
                print(f"Ключ {key} не найден в history")
        plt.xlabel("Iterations (Trees)")
        plt.ylabel("Metric Value")
        plt.title("Boosting Learning Curve")
        plt.legend()
        plt.grid(True)
        plt.show()

    def get_feature_importance(self, X: np.ndarray | None = None, y: np.ndarray | None = None, type="split"):
        if not hasattr(self, 'models') or len(self.models) == 0:
            raise ValueError("Сначала обучите модель (вызовите fit)")
            
        n_features = None
        for m in self.models:
            if not isinstance(m, int):
                n_features = m.n_features_in_
                break
                
        if n_features is None:
            return np.array([])

        importances = np.zeros(n_features)

        if type == "split":
            for model, gamma in zip(self.models, self.gammas):
                if isinstance(model, int):
                    continue
                importances += model.feature_importances_ * abs(gamma)
                
        elif type == "gain":
            for model, gamma in zip(self.models, self.gammas):
                if isinstance(model, int):
                    continue
                tree = model.tree_
                for node_idx in range(tree.node_count):
                    if tree.children_left[node_idx] != tree.children_right[node_idx]:
                        feature = tree.feature[node_idx]
                        left_idx = tree.children_left[node_idx]
                        right_idx = tree.children_right[node_idx]
                        
                        val_parent = tree.value[node_idx][0][0]
                        val_left = tree.value[left_idx][0][0]
                        val_right = tree.value[right_idx][0][0]
                        
                        n_parent = tree.weighted_n_node_samples[node_idx]
                        n_left = tree.weighted_n_node_samples[left_idx]
                        n_right = tree.weighted_n_node_samples[right_idx]
                        
                        gain_val = (n_parent * (val_parent**2)) - (n_left * (val_left**2) + n_right * (val_right**2))
                        importances[feature] += abs(gain_val) * abs(gamma)
                        
        if importances.sum() > 0:
            importances = importances / importances.sum()
            
        return importances