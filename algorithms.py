"""Small, dependency-free classifiers for learning and experimentation."""

from collections import Counter
from dataclasses import dataclass
from math import exp, log, pi, sqrt


def squared_distance(a, b):
    """Return the sum of squared differences between two feature rows."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


class StandardScaler:
    """Standardize features using means and scales learned from training data."""

    def fit(self, X):
        """Learn the mean and standard deviation of each feature in X."""
        self.means = [sum(col) / len(col) for col in zip(*X)]
        self.scales = [
            sqrt(sum((value - mean) ** 2 for value in col) / len(col)) or 1.0
            for col, mean in zip(zip(*X), self.means)
        ]
        return self

    def transform(self, X):
        """Scale feature rows using the statistics learned by fit."""
        return [
            [(value - mean) / scale for value, mean, scale in zip(row, self.means, self.scales)]
            for row in X
        ]


class KNN:
    """Classify rows by a majority vote of their nearest neighbors."""

    def __init__(self, k=5):
        """Set the number of neighbors used for each prediction."""
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k

    def fit(self, X, y):
        """Store labeled training rows for distance comparisons."""
        self.X, self.y = X, y
        return self

    def predict(self, X):
        """Predict labels for rows in X using Euclidean distance."""
        predictions = []
        for row in X:
            neighbors = sorted(
                range(len(self.X)), key=lambda i: squared_distance(row, self.X[i])
            )[: self.k]
            counts = Counter(self.y[i] for i in neighbors)
            predictions.append(min(counts, key=lambda label: (-counts[label], label)))
        return predictions


class GaussianNB:
    """Classify rows with per-class Gaussian feature distributions."""

    def fit(self, X, y):
        """Estimate class priors, feature means, and variances."""
        self.classes = sorted(set(y))
        self.stats = {}
        for label in self.classes:
            rows = [row for row, target in zip(X, y) if target == label]
            means = [sum(col) / len(rows) for col in zip(*rows)]
            variances = [
                sum((value - mean) ** 2 for value in col) / len(rows) + 1e-9
                for col, mean in zip(zip(*rows), means)
            ]
            self.stats[label] = (len(rows) / len(X), means, variances)
        return self

    def predict(self, X):
        """Predict the most likely class for each row in X."""
        def score(row, label):
            """Return the log posterior score of a row for one class."""
            prior, means, variances = self.stats[label]
            return log(prior) - sum(
                0.5 * log(2 * pi * variance) + (value - mean) ** 2 / (2 * variance)
                for value, mean, variance in zip(row, means, variances)
            )

        return [max(self.classes, key=lambda label: score(row, label)) for row in X]


@dataclass
class Node:
    """Represent a decision tree leaf or a binary feature split."""

    prediction: str
    feature: int | None = None
    threshold: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None


class DecisionTree:
    """Classify rows with greedy Gini impurity splits."""

    def __init__(self, max_depth=3, min_samples_split=2):
        """Set the depth and sample limits for tree construction."""
        if max_depth < 1 or min_samples_split < 2:
            raise ValueError("max_depth must be >= 1 and min_samples_split must be >= 2")
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        """Build a decision tree from labeled training rows."""
        self.root = self._build(X, y, 0)
        return self

    def _build(self, X, y, depth):
        """Recursively choose the best split for a subset of rows."""
        counts = Counter(y)
        prediction = min(counts, key=lambda label: (-counts[label], label))
        node = Node(prediction)
        if depth >= self.max_depth or len(counts) == 1 or len(y) < self.min_samples_split:
            return node

        best = None
        for feature in range(len(X[0])):
            values = sorted(set(row[feature] for row in X))
            for low, high in zip(values, values[1:]):
                threshold = (low + high) / 2
                left = [i for i, row in enumerate(X) if row[feature] <= threshold]
                right = [i for i, row in enumerate(X) if row[feature] > threshold]
                impurity = sum(
                    len(group) / len(y) * (1 - sum((count / len(group)) ** 2 for count in Counter(y[i] for i in group).values()))
                    for group in (left, right)
                )
                candidate = (impurity, feature, threshold)
                if best is None or candidate < best[0]:
                    best = (candidate, left, right)

        parent_impurity = 1 - sum((count / len(y)) ** 2 for count in counts.values())
        if best is None or best[0][0] >= parent_impurity:
            return node
        (_, feature, threshold), left, right = best
        node.feature, node.threshold = feature, threshold
        node.left = self._build([X[i] for i in left], [y[i] for i in left], depth + 1)
        node.right = self._build([X[i] for i in right], [y[i] for i in right], depth + 1)
        return node

    def predict(self, X):
        """Follow the learned tree to predict a label for each row."""
        predictions = []
        for row in X:
            node = self.root
            while node.feature is not None:
                node = node.left if row[node.feature] <= node.threshold else node.right
            predictions.append(node.prediction)
        return predictions


class SoftmaxRegression:
    """Classify rows with multiclass logistic regression."""

    def __init__(self, learning_rate=0.1, epochs=1000):
        """Set the gradient descent learning rate and epoch count."""
        if learning_rate <= 0 or epochs < 1:
            raise ValueError("learning_rate must be positive and epochs must be >= 1")
        self.learning_rate = learning_rate
        self.epochs = epochs

    def fit(self, X, y):
        """Learn class weights by minimizing cross-entropy."""
        self.classes = sorted(set(y))
        self.weights = [[0.0] * (len(X[0]) + 1) for _ in self.classes]
        label_index = {label: i for i, label in enumerate(self.classes)}
        for _ in range(self.epochs):
            gradients = [[0.0] * len(self.weights[0]) for _ in self.classes]
            for row, label in zip(X, y):
                features = [1.0] + row
                probs = self._probabilities(features)
                for c in range(len(self.classes)):
                    error = probs[c] - (c == label_index[label])
                    for j, value in enumerate(features):
                        gradients[c][j] += error * value
            for c in range(len(self.classes)):
                for j in range(len(self.weights[c])):
                    self.weights[c][j] -= self.learning_rate * gradients[c][j] / len(X)
        return self

    def _probabilities(self, features):
        """Convert class scores to probabilities with stable softmax."""
        scores = [sum(w * x for w, x in zip(weights, features)) for weights in self.weights]
        shifted = [exp(score - max(scores)) for score in scores]
        return [value / sum(shifted) for value in shifted]

    def predict(self, X):
        """Predict the highest-probability class for each row in X."""
        predictions = []
        for row in X:
            probabilities = self._probabilities([1.0] + row)
            predictions.append(self.classes[max(range(len(self.classes)), key=lambda c: probabilities[c])])
        return predictions
