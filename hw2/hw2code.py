import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def find_best_split(feature_vector, target_vector):
    """
    Критерий Джини для разбиения: минус взвешенная сумма неоднородностей
    двух дочерних узлов. Неоднородность узла равна 1 - p₀² - p₁².

    Возвращает пороги между соседними различными значениями, значения
    критерия, лучший порог и лучший критерий. При равенстве выбирается
    наименьший порог.
    """
    feature = np.asarray(feature_vector, dtype=float)
    target = np.asarray(target_vector)
    order = np.argsort(feature, kind="stable")
    values = feature[order]
    borders = np.flatnonzero(values[1:] > values[:-1])
    lower, upper = values[borders], values[borders + 1]
    thresholds = lower / 2 + upper / 2
    thresholds = np.where(thresholds > lower, thresholds, upper)
    if borders.size == 0:
        return thresholds, np.empty(0), None, None

    positives = np.cumsum(target[order] == target[order[0]])
    left_size = borders + 1
    right_size = len(values) - left_size
    left_positive = positives[borders]
    right_positive = positives[-1] - left_positive
    ginis = -2 / len(values) * (
        left_positive * (left_size - left_positive) / left_size
        + right_positive * (right_size - right_positive) / right_size
    )
    best = np.flatnonzero(ginis >= ginis.max() - 4 * np.finfo(float).eps)[0]
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_limit(value, minimum, n_samples):
        if value is None:
            return minimum
        if isinstance(value, (int, np.integer)) and value >= minimum:
            return int(value)
        if isinstance(value, (float, np.floating)) and 0 < value <= 1:
            return max(minimum, int(np.ceil(value * n_samples)))
        raise ValueError(f"Expected an integer >= {minimum} or a fraction in (0, 1]")

    def _fit_node(self, sub_X, sub_y, node, depth):
        n = len(sub_y)
        positives = np.count_nonzero(sub_y)
        node["type"] = "terminal"
        node["class"] = self.classes_[int(2 * positives > n)]
        self._depth = max(self._depth, depth)
        if (positives in (0, n) or n < self._min_samples_split
                or n < 2 * self._min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)):
            return

        best_score = -np.inf
        for feature, feature_type in enumerate(self.feature_types):
            values = sub_X[:, feature]
            if feature_type == "categorical":
                categories, inverse, counts = np.unique(
                    values, return_inverse=True, return_counts=True
                )
                rates = np.bincount(inverse, weights=sub_y) / counts
                ranks = np.argsort(np.argsort(rates, kind="stable"))
                values = ranks[inverse]

            thresholds, scores, _, _ = find_best_split(values, sub_y)
            if self._min_samples_leaf > 1:
                counts_left = np.searchsorted(np.sort(values), thresholds, side="left")
                valid = (counts_left >= self._min_samples_leaf) & (n - counts_left >= self._min_samples_leaf)
                thresholds, scores = thresholds[valid], scores[valid]
            if scores.size == 0:
                continue

            index = np.flatnonzero(scores >= scores.max() - 4 * np.finfo(float).eps)[0]
            if scores[index] <= best_score + 4 * np.finfo(float).eps:
                continue
            best_score = scores[index]
            best_feature = feature
            best_threshold = thresholds[index]
            best_split = values < best_threshold
            if feature_type == "categorical":
                best_categories = frozenset(categories[ranks < best_threshold])

        if best_score == -np.inf:
            return

        node["type"] = "nonterminal"
        node["feature_split"] = best_feature
        if self.feature_types[best_feature] == "real":
            node["threshold"] = best_threshold
        else:
            node["categories_split"] = best_categories
        left, right = {}, {}
        node["left_child"], node["right_child"] = left, right
        self._fit_node(sub_X[best_split], sub_y[best_split], left, depth + 1)
        self._fit_node(sub_X[~best_split], sub_y[~best_split], right, depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self.feature_types[feature] == "real":
                go_left = x[feature] < node["threshold"]
            else:
                go_left = x[feature] in node["categories_split"]
            node = node["left_child" if go_left else "right_child"]
        return node["class"]

    def _matrix(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != len(self.feature_types):
            raise ValueError("X must have one column per feature type")
        numeric = [i for i, kind in enumerate(self.feature_types) if kind == "real"]
        if not numeric or X.dtype.kind in "biuf":
            return X
        numbers = X[:, numeric].astype(float)
        if len(numeric) == X.shape[1]:
            return numbers
        result = X.astype(object)
        result[:, numeric] = numbers
        return result

    def fit(self, X, y):
        if any(kind not in ("real", "categorical") for kind in self.feature_types):
            raise ValueError("Unknown feature type")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")
        X = self._matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or len(y) == 0 or X.shape[1] == 0:
            raise ValueError("Expected nonempty X and one label per row")
        classes, target = np.unique(y, return_inverse=True)
        if len(classes) > 2:
            raise ValueError("Only binary classification is supported")

        self._min_samples_split = self._sample_limit(self.min_samples_split, 2, len(y))
        self._min_samples_leaf = self._sample_limit(self.min_samples_leaf, 1, len(y))
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self._tree = {}
        self._depth = 0
        self._fit_node(X, target, self._tree, depth=0)
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = self._matrix(X)
        return np.array([self._predict_node(x, self._tree) for x in X], dtype=self.classes_.dtype)

    def get_depth(self):
        check_is_fitted(self)
        return self._depth
