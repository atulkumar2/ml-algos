# ML algorithms practice

Four small classifiers implemented with Python's standard library. The included
[UCI Iris dataset](https://archive.ics.uci.edu/dataset/53/iris) has 150 flowers,
four measurements, and three species. It is licensed CC BY 4.0; the original
data is in [`data/iris.csv`](data/iris.csv).

Requires Python 3.10 or newer. No package installation or network connection is
needed after cloning.

```bash
python3 experiment.py
python3 experiment.py --model knn --k 9
python3 experiment.py --model decision-tree --max-depth 5
python3 experiment.py --model softmax --learning-rate 0.05 --epochs 2000
python3 experiment.py --seed 7 --test-size 0.3
```

`--model` accepts `knn`, `naive-bayes`, `decision-tree`, `softmax`, or `all`.
Each run makes a seeded, stratified train/test split. KNN and softmax use
standardized features; the scaler is fitted only on training rows. The output
shows test accuracy and a confusion matrix. Try changing the seed as well as
the model settings: 30 test rows give a noisy estimate, so a single score does
not establish which algorithm is generally best.

The implementations are deliberately compact for reading and modification:

- `KNN`: Euclidean distance and majority vote.
- `GaussianNB`: per-class Gaussian feature distributions.
- `DecisionTree`: greedy Gini impurity splits.
- `SoftmaxRegression`: multiclass gradient descent on cross-entropy.

Run the small correctness checks with `python3 -m unittest discover -s tests`.
