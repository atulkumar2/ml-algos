"""Correctness checks for the initial Iris experiment and classifiers."""

import unittest

from algorithms import DecisionTree, GaussianNB, KNN, SoftmaxRegression, StandardScaler
from experiment import evaluate, load_iris, stratified_split


class ExperimentTests(unittest.TestCase):
    """Check data handling, model predictions, and evaluation output."""

    def test_dataset_and_split(self):
        """Load all Iris rows and produce a reproducible stratified split."""
        X, y = load_iris()
        self.assertEqual((len(X), len(set(y))), (150, 3))
        a = stratified_split(X, y, seed=7)
        self.assertEqual(a, stratified_split(X, y, seed=7))
        self.assertEqual((len(a[0]), len(a[1])), (120, 30))
        self.assertEqual({label: a[3].count(label) for label in set(y)}, {label: 10 for label in set(y)})

    def test_scaler_uses_training_values(self):
        """Transform new rows using statistics from the training rows."""
        scaler = StandardScaler().fit([[0.0], [2.0]])
        self.assertEqual(scaler.transform([[1.0], [3.0]]), [[0.0], [2.0]])

    def test_models_on_separable_examples(self):
        """Fit each classifier to a simple linearly separable dataset."""
        X = [[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]]
        y = ["a", "a", "a", "b", "b", "b"]
        for model in (KNN(1), GaussianNB(), DecisionTree(2), SoftmaxRegression(0.1, 200)):
            with self.subTest(model=type(model).__name__):
                self.assertEqual(model.fit(X, y).predict([[-1.5], [1.5]]), ["a", "b"])

    def test_evaluation(self):
        """Count correct predictions and confusion matrix entries."""
        accuracy, matrix = evaluate(["a", "b", "b"], ["a", "a", "b"], ["a", "b"])
        self.assertAlmostEqual(accuracy, 2 / 3)
        self.assertEqual(matrix, [[1, 0], [1, 1]])


if __name__ == "__main__":
    unittest.main()
