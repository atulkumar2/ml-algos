"""Run and compare basic classifiers on the UCI Iris dataset."""

import argparse
import csv
import random
from collections import Counter
from pathlib import Path

from algorithms import DecisionTree, GaussianNB, KNN, SoftmaxRegression, StandardScaler


DATA_PATH = Path(__file__).parent / "data" / "iris.csv"
MODELS = ("knn", "naive-bayes", "decision-tree", "softmax")


def load_iris(path=DATA_PATH):
    """Load Iris measurements and species labels from a CSV file."""
    X, y = [], []
    with path.open(newline="") as file:
        for row in csv.reader(file):
            if not row:
                continue
            if len(row) != 5:
                raise ValueError(f"Expected 5 columns, got {len(row)}: {row}")
            X.append([float(value) for value in row[:4]])
            y.append(row[4])
    if not X:
        raise ValueError("Dataset is empty")
    return X, y


def stratified_split(X, y, test_size=0.2, seed=42):
    """Split rows into train and test sets while preserving each class."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = random.Random(seed)
    by_class = {}
    for index, label in enumerate(y):
        by_class.setdefault(label, []).append(index)
    train, test = [], []
    for indices in by_class.values():
        if len(indices) < 2:
            raise ValueError("Each class needs at least 2 samples")
        rng.shuffle(indices)
        count = min(len(indices) - 1, max(1, round(len(indices) * test_size)))
        test.extend(indices[:count])
        train.extend(indices[count:])
    rng.shuffle(train)
    rng.shuffle(test)
    return [X[i] for i in train], [X[i] for i in test], [y[i] for i in train], [y[i] for i in test]


def evaluate(actual, predicted, labels):
    """Return accuracy and a confusion matrix ordered by labels."""
    accuracy = sum(a == p for a, p in zip(actual, predicted)) / len(actual)
    matrix = [[sum(a == expected and p == predicted_label for a, p in zip(actual, predicted))
               for predicted_label in labels] for expected in labels]
    return accuracy, matrix


def main():
    """Parse command-line options and evaluate the selected classifiers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("all",) + MODELS, default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--k", type=int, default=5, help="Number of neighbors for KNN")
    parser.add_argument("--max-depth", type=int, default=3, help="Maximum tree depth")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=1000)
    args = parser.parse_args()

    X, y = load_iris()
    X_train, X_test, y_train, y_test = stratified_split(X, y, args.test_size, args.seed)
    # Fit preprocessing on training data only, avoiding information from the test set.
    scaler = StandardScaler().fit(X_train)
    scaled_train, scaled_test = scaler.transform(X_train), scaler.transform(X_test)
    models = {
        "knn": (KNN(args.k), scaled_train, scaled_test),
        "naive-bayes": (GaussianNB(), X_train, X_test),
        "decision-tree": (DecisionTree(args.max_depth), X_train, X_test),
        "softmax": (SoftmaxRegression(args.learning_rate, args.epochs), scaled_train, scaled_test),
    }
    labels = sorted(set(y))
    print(f"Iris: {len(X_train)} training / {len(X_test)} test rows; seed={args.seed}")
    print(f"Test class counts: {dict(sorted(Counter(y_test).items()))}")
    selected = MODELS if args.model == "all" else (args.model,)
    for name in selected:
        model, train, test = models[name]
        predictions = model.fit(train, y_train).predict(test)
        accuracy, matrix = evaluate(y_test, predictions, labels)
        print(f"\n{name}: accuracy = {accuracy:.1%} ({sum(a == p for a, p in zip(y_test, predictions))}/{len(y_test)})")
        print("Confusion matrix (rows=actual, columns=predicted):")
        print(" " * 19 + " ".join(f"{label.removeprefix('Iris-'):>10}" for label in labels))
        for label, row in zip(labels, matrix):
            print(f"{label.removeprefix('Iris-'):>18} " + " ".join(f"{count:>10}" for count in row))


if __name__ == "__main__":
    main()
