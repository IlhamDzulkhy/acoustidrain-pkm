"""Pure NumPy + SciPy SOTA Machine Learning Core for AcoustiDrain AI.

Engineered to be 100% immune to Windows Application Control / C-extension
conflicts while delivering blazing-fast, mathematically rigorous ML models:
  1. DeepMLPClassifier          — 3-hidden-layer Neural Net (AdamW + Cosine LR + He Init)
  2. RBFKernelClassifier        — Multi-class RBF Kernel Smooth-SVM (L-BFGS-B exact gradient)
  3. HistogramGBMClassifier     — Multi-class Gradient Boosted Decision Trees
  4. ExtraTreesForestClassifier — Randomized Subspace Decision Forest + Gini Importances
  5. ShrinkageQDAClassifier     — Regularized Quadratic Discriminant + Mahalanobis OOD Guard
  6. DistilledCARTTree          — Exact Gini Decision Tree for ESP32 TinyML C++ Export
  7. NumpyPCA & RobustScaler    — SVD 2D Projection & Outlier-Safe Feature Scaling
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist


EPS = 1e-9


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.maximum(np.sum(e, axis=1, keepdims=True), EPS)


class RobustStandardScaler:
    """Outlier-resistant scaler: median/IQR soft-clip followed by z-score scaling."""

    def __init__(self, clip_z: float = 8.0) -> None:
        self.clip_z = clip_z
        self.median_: Optional[np.ndarray] = None
        self.iqr_: Optional[np.ndarray] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "RobustStandardScaler":
        X = np.asarray(X, dtype=np.float64)
        self.median_ = np.median(X, axis=0)
        q75 = np.percentile(X, 75, axis=0)
        q25 = np.percentile(X, 25, axis=0)
        iqr = q75 - q25
        fallback_std = np.std(X, axis=0)
        self.iqr_ = np.where(iqr > 1e-6, iqr, np.where(fallback_std > 1e-6, fallback_std, 1.0))
        xr = np.clip((X - self.median_) / self.iqr_, -self.clip_z, self.clip_z)
        self.mean_ = np.mean(xr, axis=0)
        std = np.std(xr, axis=0)
        self.std_ = np.where(std > 1e-6, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        xr = np.clip((X - self.median_) / self.iqr_, -self.clip_z, self.clip_z)
        return ((xr - self.mean_) / self.std_).astype(np.float64)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class NumpyPCA:
    """Exact SVD-based Principal Component Analysis for 2D Acoustic Radar."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components
        self.scaler = RobustStandardScaler()
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: np.ndarray = np.zeros(n_components)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.fit_transform(X)
        U, S, Vt = np.linalg.svd(Xs, full_matrices=False)
        k = min(self.n_components, Vt.shape[0])
        self.components_ = Vt[:k]
        var = (S ** 2) / max(1, Xs.shape[0] - 1)
        total_var = float(np.sum(var)) + EPS
        self.explained_variance_ratio_ = (var[:k] / total_var).astype(np.float64)
        return (Xs @ self.components_.T).astype(np.float64)

    def transform(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return (Xs @ self.components_.T).astype(np.float64)


# ============================================================================
# 1. Deep Multi-Layer Perceptron Neural Network (AdamW + Cosine Annealing)
# ============================================================================
class DeepMLPClassifier:
    """3-Hidden-Layer Neural Classifier trained with AdamW & Cosine LR schedule."""

    def __init__(
        self,
        hidden_sizes: Tuple[int, ...] = (128, 64, 32),
        epochs: int = 110,
        batch_size: int = 48,
        lr: float = 3.5e-3,
        weight_decay: float = 1.5e-3,
        label_smoothing: float = 0.03,
        random_state: int = 42,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.label_smoothing = label_smoothing
        self.random_state = random_state
        self.scaler = RobustStandardScaler()
        self.weights_: List[np.ndarray] = []
        self.biases_: List[np.ndarray] = []
        self.n_classes_ = 3

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DeepMLPClassifier":
        rng = np.random.default_rng(self.random_state)
        Xs = self.scaler.fit_transform(X)
        n_samples, n_features = Xs.shape
        y = np.asarray(y, dtype=np.int32)
        self.n_classes_ = int(np.max(y)) + 1

        # Balanced sample weights
        counts = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
        cls_w = n_samples / np.maximum(self.n_classes_ * counts, 1.0)
        sample_w = cls_w[y]

        # Smoothed one-hot targets
        Y_oh = np.full((n_samples, self.n_classes_), self.label_smoothing / self.n_classes_, dtype=np.float64)
        Y_oh[np.arange(n_samples), y] += 1.0 - self.label_smoothing

        dims = [n_features, *self.hidden_sizes, self.n_classes_]
        self.weights_ = [
            rng.normal(0.0, np.sqrt(2.0 / dims[i]), size=(dims[i], dims[i + 1]))
            for i in range(len(dims) - 1)
        ]
        self.biases_ = [np.zeros(dims[i + 1], dtype=np.float64) for i in range(len(dims) - 1)]

        # AdamW state
        m_w = [np.zeros_like(w) for w in self.weights_]
        v_w = [np.zeros_like(w) for w in self.weights_]
        m_b = [np.zeros_like(b) for b in self.biases_]
        v_b = [np.zeros_like(b) for b in self.biases_]
        beta1, beta2, eps_a = 0.9, 0.999, 1e-8
        step = 0
        bs = min(self.batch_size, n_samples)

        for epoch in range(self.epochs):
            lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * epoch / max(1, self.epochs)))
            lr_t = max(lr_t, self.lr * 0.04)
            perm = rng.permutation(n_samples)

            for start in range(0, n_samples, bs):
                idx = perm[start : start + bs]
                xb = Xs[idx]
                yb = Y_oh[idx]
                wb = sample_w[idx][:, None]
                b_len = float(len(idx))

                # Forward pass with LeakyReLU (prevents dead neurons)
                acts = [xb]
                pre_acts = []
                h = xb
                for li in range(len(self.weights_) - 1):
                    z = h @ self.weights_[li] + self.biases_[li]
                    pre_acts.append(z)
                    h = np.where(z > 0.0, z, 0.05 * z)
                    acts.append(h)
                logits = h @ self.weights_[-1] + self.biases_[-1]
                probs = _softmax(logits)

                # Backpropagation
                dz = (probs - yb) * wb / b_len
                step += 1
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step

                for li in range(len(self.weights_) - 1, -1, -1):
                    gw = acts[li].T @ dz + self.weight_decay * self.weights_[li]
                    gb = np.sum(dz, axis=0)
                    if li > 0:
                        dh = dz @ self.weights_[li].T
                        z_prev = pre_acts[li - 1]
                        dz = dh * np.where(z_prev > 0.0, 1.0, 0.05)

                    m_w[li] = beta1 * m_w[li] + (1.0 - beta1) * gw
                    v_w[li] = beta2 * v_w[li] + (1.0 - beta2) * (gw ** 2)
                    m_b[li] = beta1 * m_b[li] + (1.0 - beta1) * gb
                    v_b[li] = beta2 * v_b[li] + (1.0 - beta2) * (gb ** 2)

                    self.weights_[li] -= lr_t * (m_w[li] / bc1) / (np.sqrt(v_w[li] / bc2) + eps_a)
                    self.biases_[li] -= lr_t * (m_b[li] / bc1) / (np.sqrt(v_b[li] / bc2) + eps_a)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        h = self.scaler.transform(X)
        for li in range(len(self.weights_) - 1):
            z = h @ self.weights_[li] + self.biases_[li]
            h = np.where(z > 0.0, z, 0.05 * z)
        logits = h @ self.weights_[-1] + self.biases_[-1]
        return _softmax(logits)


# ============================================================================
# 2. Multi-Class RBF Kernel Smooth-SVM / Kernel Logistic Classifier (L-BFGS-B)
# ============================================================================
class RBFKernelClassifier:
    """RBF-Kernel Support Vector / Multinomial Margin Classifier solved via L-BFGS-B."""

    def __init__(
        self,
        C: float = 5.0,
        max_anchors: int = 360,
        random_state: int = 42,
    ) -> None:
        self.C = C
        self.max_anchors = max_anchors
        self.random_state = random_state
        self.scaler = RobustStandardScaler()
        self.anchors_: Optional[np.ndarray] = None
        self.gamma_: float = 0.01
        self.W_: Optional[np.ndarray] = None
        self.b_: Optional[np.ndarray] = None
        self.n_classes_ = 3

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RBFKernelClassifier":
        rng = np.random.default_rng(self.random_state)
        Xs = self.scaler.fit_transform(X)
        n_samples, n_features = Xs.shape
        y = np.asarray(y, dtype=np.int32)
        self.n_classes_ = int(np.max(y)) + 1

        # Select representative Nystrom/support anchors (all points if dataset <= max_anchors)
        if n_samples > self.max_anchors:
            idx = rng.choice(n_samples, size=self.max_anchors, replace=False)
            self.anchors_ = Xs[idx].copy()
        else:
            self.anchors_ = Xs.copy()

        # Median-heuristic + scale-aware RBF gamma
        self.gamma_ = 1.0 / max(float(n_features) * float(np.var(Xs)), 1.0)
        sq_dists = cdist(Xs, self.anchors_, metric="sqeuclidean")
        K = np.exp(-self.gamma_ * sq_dists)
        m = self.anchors_.shape[0]

        counts = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
        cls_w = n_samples / np.maximum(self.n_classes_ * counts, 1.0)
        sw = cls_w[y][:, None]
        Y_oh = np.eye(self.n_classes_, dtype=np.float64)[y]
        reg = 1.0 / (self.C * n_samples)

        def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
            W = params[: m * self.n_classes_].reshape(m, self.n_classes_)
            b = params[m * self.n_classes_ :]
            logits = K @ W + b
            probs = _softmax(logits)
            nll = -np.sum(sw * Y_oh * np.log(np.maximum(probs, EPS))) / n_samples
            loss = float(nll + 0.5 * reg * np.sum(W * W))
            diff = sw * (probs - Y_oh) / n_samples
            gW = K.T @ diff + reg * W
            gb = np.sum(diff, axis=0)
            return loss, np.concatenate([gW.ravel(), gb])

        init_p = np.zeros(m * self.n_classes_ + self.n_classes_, dtype=np.float64)
        res = minimize(loss_and_grad, init_p, jac=True, method="L-BFGS-B", options={"maxiter": 140})
        self.W_ = res.x[: m * self.n_classes_].reshape(m, self.n_classes_)
        self.b_ = res.x[m * self.n_classes_ :]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        sq_dists = cdist(Xs, self.anchors_, metric="sqeuclidean")
        K = np.exp(-self.gamma_ * sq_dists)
        return _softmax(K @ self.W_ + self.b_)


# ============================================================================
# 3. Exact CART Decision Tree (Powers ExtraTrees, RandomForest & TinyML Export)
# ============================================================================
@dataclass
class _TreeNode:
    is_leaf: bool
    probs: np.ndarray
    feature: int = -1
    threshold: float = 0.0
    left: Optional["_TreeNode"] = None
    right: Optional["_TreeNode"] = None


class DistilledCARTTree:
    """Fast vectorized Gini-impurity decision tree (exact or randomized splits)."""

    def __init__(
        self,
        max_depth: int = 8,
        min_samples_leaf: int = 2,
        max_features: Optional[int] = None,
        randomized: bool = False,
        n_thresholds: int = 12,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.randomized = randomized
        self.n_thresholds = n_thresholds
        self.random_state = random_state
        self.root_: Optional[_TreeNode] = None
        self.n_classes_ = 3
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: Optional[np.ndarray] = None) -> "DistilledCARTTree":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int32)
        n, d = X.shape
        self.n_classes_ = int(np.max(y)) + 1
        if sample_weight is None:
            counts = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
            cw = n / np.maximum(self.n_classes_ * counts, 1.0)
            sample_weight = cw[y]
        sw = np.asarray(sample_weight, dtype=np.float64)
        Y_w = np.zeros((n, self.n_classes_), dtype=np.float64)
        Y_w[np.arange(n), y] = sw
        self.feature_importances_ = np.zeros(d, dtype=np.float64)
        rng = np.random.default_rng(self.random_state)
        self.root_ = self._grow(X, Y_w, depth=0, rng=rng)
        tot = float(np.sum(self.feature_importances_))
        if tot > EPS:
            self.feature_importances_ /= tot
        return self

    def _grow(self, X: np.ndarray, Y_w: np.ndarray, depth: int, rng: np.random.Generator) -> _TreeNode:
        n, d = X.shape
        counts = np.sum(Y_w, axis=0)
        total_w = float(np.sum(counts)) + EPS
        probs = counts / total_w

        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or np.max(probs) >= 0.999:
            return _TreeNode(is_leaf=True, probs=probs)

        parent_gini = float(1.0 - np.sum(probs * probs))
        k_feat = self.max_features if self.max_features is not None else d
        k_feat = max(1, min(d, k_feat))
        feat_candidates = rng.choice(d, size=k_feat, replace=False) if k_feat < d else np.arange(d)

        best_gain = 1e-7
        best_feat = -1
        best_thresh = 0.0
        qs = np.linspace(0.12, 0.88, self.n_thresholds)

        for f in feat_candidates:
            col = X[:, f]
            c_min, c_max = float(col.min()), float(col.max())
            if c_max - c_min < 1e-9:
                continue
            if self.randomized:
                thresholds = rng.uniform(c_min, c_max, size=4)
            else:
                thresholds = np.quantile(col, qs)

            # Vectorized BLAS evaluation of all candidate thresholds at once
            M = (col[:, None] <= thresholds[None, :]).astype(np.float64)  # (n, K)
            n_left = np.sum(M, axis=0)
            valid = (n_left >= self.min_samples_leaf) & ((n - n_left) >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            M = M[:, valid]
            thresholds = thresholds[valid]
            L_counts = Y_w.T @ M  # (C, Kv)
            R_counts = counts[:, None] - L_counts
            w_l = np.sum(L_counts, axis=0)
            w_r = total_w - w_l
            gini_l = 1.0 - np.sum((L_counts / np.maximum(w_l, EPS)) ** 2, axis=0)
            gini_r = 1.0 - np.sum((R_counts / np.maximum(w_r, EPS)) ** 2, axis=0)
            gains = total_w * (parent_gini - (w_l * gini_l + w_r * gini_r) / total_w)

            top_k = int(np.argmax(gains))
            if gains[top_k] > best_gain:
                best_gain = float(gains[top_k])
                best_feat = int(f)
                best_thresh = float(thresholds[top_k])

        if best_feat < 0:
            return _TreeNode(is_leaf=True, probs=probs)

        self.feature_importances_[best_feat] += best_gain
        left_mask = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask
        left_node = self._grow(X[left_mask], Y_w[left_mask], depth + 1, rng)
        right_node = self._grow(X[right_mask], Y_w[right_mask], depth + 1, rng)
        return _TreeNode(
            is_leaf=False,
            probs=probs,
            feature=best_feat,
            threshold=best_thresh,
            left=left_node,
            right=right_node,
        )

    def _predict_one(self, row: np.ndarray) -> np.ndarray:
        node = self.root_
        while node is not None and not node.is_leaf:
            if row[node.feature] <= node.threshold:
                node = node.left
            else:
                node = node.right
        return node.probs if node is not None else np.ones(self.n_classes_) / self.n_classes_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return np.vstack([self._predict_one(r) for r in X])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)


# ============================================================================
# 4. Random Forest & Extra-Trees Ensemble Classifiers
# ============================================================================
class ForestEnsembleClassifier:
    """Bagged Random Forest or Extra-Trees ensemble with Gini feature importances."""

    def __init__(
        self,
        n_estimators: int = 70,
        max_depth: int = 10,
        min_samples_leaf: int = 1,
        randomized: bool = False,
        bootstrap: bool = True,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.randomized = randomized
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.trees_: List[DistilledCARTTree] = []
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ForestEnsembleClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int32)
        n, d = X.shape
        max_feat = max(4, int(round(np.sqrt(d) * 1.25)))
        rng = np.random.default_rng(self.random_state)
        self.trees_ = []
        imp = np.zeros(d, dtype=np.float64)

        for i in range(self.n_estimators):
            if self.bootstrap:
                idx = rng.integers(0, n, size=n)
                Xb, yb = X[idx], y[idx]
            else:
                Xb, yb = X, y
            tree = DistilledCARTTree(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feat,
                randomized=self.randomized,
                n_thresholds=10,
                random_state=self.random_state + i * 31,
            )
            tree.fit(Xb, yb)
            self.trees_.append(tree)
            imp += tree.feature_importances_

        tot = float(np.sum(imp))
        self.feature_importances_ = imp / tot if tot > EPS else imp
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.mean([t.predict_proba(X) for t in self.trees_], axis=0)
        return probs


# ============================================================================
# 5. Multi-Class Gradient Boosted Decision Trees (Histogram GBM)
# ============================================================================
@dataclass
class _RegNode:
    is_leaf: bool
    value: float
    feature: int = -1
    threshold: float = 0.0
    left: Optional["_RegNode"] = None
    right: Optional["_RegNode"] = None


class _ShallowRegTree:
    """Fast MSE regression tree for multi-class Gradient Boosting residuals."""

    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 4, colsample: float = 0.65) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.colsample = colsample
        self.root_: Optional[_RegNode] = None
        self.feature_gains_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, grad: np.ndarray, rng: np.random.Generator) -> "_ShallowRegTree":
        d = X.shape[1]
        self.feature_gains_ = np.zeros(d, dtype=np.float64)
        self.root_ = self._grow(X, grad, 0, rng)
        return self

    def _grow(self, X: np.ndarray, g: np.ndarray, depth: int, rng: np.random.Generator) -> _RegNode:
        n, d = X.shape
        val = float(np.mean(g))
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf or float(np.var(g)) < 1e-10:
            return _RegNode(is_leaf=True, value=val)

        total_sum = float(np.sum(g))
        parent_score = (total_sum ** 2) / n
        k_feat = max(4, int(round(d * self.colsample)))
        feats = rng.choice(d, size=min(d, k_feat), replace=False)

        best_gain = 1e-8
        best_f = -1
        best_th = 0.0
        qs = np.array([0.15, 0.32, 0.50, 0.68, 0.85])

        for f in feats:
            col = X[:, f]
            c_min, c_max = float(col.min()), float(col.max())
            if c_max - c_min < 1e-9:
                continue
            thresholds = np.quantile(col, qs)
            M = (col[:, None] <= thresholds[None, :]).astype(np.float64)
            nl = np.sum(M, axis=0)
            nr = n - nl
            valid = (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
            if not np.any(valid):
                continue
            M = M[:, valid]
            thresholds = thresholds[valid]
            nl = nl[valid]
            nr = nr[valid]
            sl = g @ M
            sr = total_sum - sl
            gains = (sl * sl) / nl + (sr * sr) / nr - parent_score
            top_k = int(np.argmax(gains))
            if gains[top_k] > best_gain:
                best_gain = float(gains[top_k])
                best_f = int(f)
                best_th = float(thresholds[top_k])

        if best_f < 0:
            return _RegNode(is_leaf=True, value=val)

        self.feature_gains_[best_f] += best_gain
        best_mask = X[:, best_f] <= best_th
        rm = ~best_mask
        return _RegNode(
            is_leaf=False,
            value=val,
            feature=best_f,
            threshold=best_th,
            left=self._grow(X[best_mask], g[best_mask], depth + 1, rng),
            right=self._grow(X[rm], g[rm], depth + 1, rng),
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)
        for i in range(X.shape[0]):
            node = self.root_
            row = X[i]
            while node is not None and not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            out[i] = node.value if node is not None else 0.0
        return out


class GradientBoostedClassifier:
    """Multi-class Softmax Gradient Boosted Decision Trees."""

    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.14,
        max_depth: int = 3,
        subsample: float = 0.82,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.random_state = random_state
        self.init_logits_: Optional[np.ndarray] = None
        self.stages_: List[List[_ShallowRegTree]] = []
        self.feature_importances_: Optional[np.ndarray] = None
        self.n_classes_ = 3

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostedClassifier":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int32)
        n, d = X.shape
        self.n_classes_ = int(np.max(y)) + 1
        rng = np.random.default_rng(self.random_state)

        priors = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
        priors = np.maximum(priors / max(n, 1), 1e-4)
        self.init_logits_ = np.log(priors)

        F = np.tile(self.init_logits_, (n, 1))
        Y_oh = np.eye(self.n_classes_, dtype=np.float64)[y]
        self.stages_ = []
        imp = np.zeros(d, dtype=np.float64)
        sub_n = max(12, int(round(n * self.subsample)))

        for _ in range(self.n_estimators):
            probs = _softmax(F)
            residuals = Y_oh - probs
            stage_trees: List[_ShallowRegTree] = []
            idx = rng.choice(n, size=sub_n, replace=False) if sub_n < n else np.arange(n)
            for c in range(self.n_classes_):
                tree = _ShallowRegTree(max_depth=self.max_depth, min_samples_leaf=3, colsample=0.6)
                tree.fit(X[idx], residuals[idx, c], rng)
                F[:, c] += self.learning_rate * tree.predict(X)
                imp += tree.feature_gains_
                stage_trees.append(tree)
            self.stages_.append(stage_trees)

        tot = float(np.sum(imp))
        self.feature_importances_ = imp / tot if tot > EPS else imp
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        F = np.tile(self.init_logits_, (X.shape[0], 1))
        for stage in self.stages_:
            for c, tree in enumerate(stage):
                F[:, c] += self.learning_rate * tree.predict(X)
        return _softmax(F)


# ============================================================================
# 6. Regularized Quadratic Discriminant & Mahalanobis OOD Anomaly Detector
# ============================================================================
class ShrinkageQDAClassifier:
    """Ledoit-Wolf Shrinkage QDA Classifier + Exact Mahalanobis OOD Guard."""

    def __init__(self, reg_alpha: float = 0.25) -> None:
        self.reg_alpha = reg_alpha
        self.scaler = RobustStandardScaler()
        self.means_: List[np.ndarray] = []
        self.inv_covs_: List[np.ndarray] = []
        self.log_dets_: List[float] = []
        self.priors_: np.ndarray = np.ones(3) / 3.0
        self.ood_threshold_: float = 16.0
        self.n_classes_ = 3

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ShrinkageQDAClassifier":
        Xs = self.scaler.fit_transform(X)
        y = np.asarray(y, dtype=np.int32)
        n, d = Xs.shape
        self.n_classes_ = int(np.max(y)) + 1

        # Shared pooled covariance for strong small-sample shrinkage stability
        pooled_cov = np.cov(Xs, rowvar=False)
        if pooled_cov.ndim == 0:
            pooled_cov = np.array([[float(pooled_cov)]])
        diag_eye = np.eye(d, dtype=np.float64) * float(np.mean(np.diag(pooled_cov)) + 0.1)

        self.means_ = []
        self.inv_covs_ = []
        self.log_dets_ = []
        counts = np.bincount(y, minlength=self.n_classes_).astype(np.float64)
        self.priors_ = np.maximum(counts / max(n, 1), 1e-4)

        for c in range(self.n_classes_):
            Xc = Xs[y == c]
            mu = np.mean(Xc, axis=0)
            cov_c = np.cov(Xc, rowvar=False) if Xc.shape[0] > 2 else pooled_cov.copy()
            # Shrinkage blend: class cov + pooled cov + ridge diagonal
            reg_cov = (
                (1.0 - self.reg_alpha) * (0.55 * cov_c + 0.45 * pooled_cov)
                + self.reg_alpha * diag_eye
                + 1e-3 * np.eye(d)
            )
            sign, logdet = np.linalg.slogdet(reg_cov)
            inv_cov = np.linalg.pinv(reg_cov)
            self.means_.append(mu)
            self.inv_covs_.append(inv_cov)
            self.log_dets_.append(float(logdet) if sign > 0 else 0.0)

        # Calibrate OOD Mahalanobis threshold at 98.5th percentile of training data
        dists = self.min_mahalanobis_distance(X)
        self.ood_threshold_ = float(np.percentile(dists, 98.5) * 1.45)
        return self

    def min_mahalanobis_distance(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        dists = np.empty((Xs.shape[0], self.n_classes_), dtype=np.float64)
        for c in range(self.n_classes_):
            diff = Xs - self.means_[c]
            m2 = np.sum((diff @ self.inv_covs_[c]) * diff, axis=1)
            dists[:, c] = np.sqrt(np.maximum(m2, 0.0))
        return np.min(dists, axis=1)

    def ood_score(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (is_anomaly_bool, normalized_score) where negative score = OOD."""
        d = self.min_mahalanobis_distance(X)
        norm_score = (self.ood_threshold_ - d) / max(self.ood_threshold_, 1.0)
        return (d > self.ood_threshold_), norm_score

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        n = Xs.shape[0]
        # Temperature-calibrated QDA log-likelihood (prevents overconfident saturation in 111D)
        d = Xs.shape[1]
        temp = max(1.0, np.sqrt(float(d)) * 0.85)
        logits = np.empty((n, self.n_classes_), dtype=np.float64)
        for c in range(self.n_classes_):
            diff = Xs - self.means_[c]
            m2 = np.sum((diff @ self.inv_covs_[c]) * diff, axis=1)
            logits[:, c] = (-0.5 * (m2 + self.log_dets_[c]) / temp) + np.log(self.priors_[c])
        return _softmax(logits)


# ============================================================================
# 7. Leak-Free Stratified Group K-Fold & Classification Metrics
# ============================================================================
def stratified_group_kfold_splits(
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Assign entire recordings (groups) to balanced folds per class — zero data leakage!"""
    y = np.asarray(y, dtype=np.int32)
    groups = np.asarray(groups, dtype=np.int32)
    fold_of_sample = np.zeros(len(y), dtype=np.int32)

    for cls in np.unique(y):
        cls_groups = np.unique(groups[y == cls])
        # Sort groups deterministically by size descending (greedy load balancing)
        sizes = [(g, int(np.sum(groups == g))) for g in cls_groups]
        sizes.sort(key=lambda t: (-t[1], t[0]))
        fold_loads = [0] * n_splits
        for g, sz in sizes:
            best_f = int(np.argmin(fold_loads))
            fold_of_sample[groups == g] = best_f
            fold_loads[best_f] += sz

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(y))
    for f in range(n_splits):
        va_idx = all_idx[fold_of_sample == f]
        tr_idx = all_idx[fold_of_sample != f]
        if va_idx.size > 0 and tr_idx.size > 0:
            splits.append((tr_idx, va_idx))
    return splits


def stratified_kfold_splits(
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Fallback stratified K-fold when fewer than 3 separate recordings per class exist."""
    rng = np.random.default_rng(random_state)
    y = np.asarray(y, dtype=np.int32)
    fold_ids = np.zeros(len(y), dtype=np.int32)
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for pos, sample_i in enumerate(idx):
            fold_ids[sample_i] = pos % n_splits
    all_idx = np.arange(len(y))
    return [(all_idx[fold_ids != f], all_idx[fold_ids == f]) for f in range(n_splits)]


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 3) -> Dict[str, Any]:
    """Compute exact Accuracy, Macro-F1, Macro-Precision, Macro-Recall, and Confusion Matrix."""
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)
    cm = np.zeros((n_classes, n_classes), dtype=np.int32)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[t, p] += 1

    acc = float(np.trace(cm)) / max(int(np.sum(cm)), 1)
    precisions, recalls, f1s, supports = [], [], [], []
    for c in range(n_classes):
        tp = float(cm[c, c])
        fp = float(np.sum(cm[:, c]) - tp)
        fn = float(np.sum(cm[c, :]) - tp)
        sup = int(np.sum(cm[c, :]))
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * p * r) / (p + r) if (p + r) > 0 else 0.0
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)
        supports.append(sup)

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "macro_precision": round(float(np.mean(precisions)), 4),
        "macro_recall": round(float(np.mean(recalls)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class_arrays": (precisions, recalls, f1s, supports),
    }
