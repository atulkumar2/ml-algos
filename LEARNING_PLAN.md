# Classical ML learning plan

Last updated: 2026-12-08

## Current status
Current topic: Linear regression — planned.
Next action: Generate ten synthetic observations and derive ordinary least squares manually.
Existing README documents KNN, Gaussian Naive Bayes, Decision Tree and Softmax Regression implementations on Iris. These are not independently validated or counted as mastered.

## Roadmap
### Phase 1 — Regression foundations
- [ ] Simple and multiple linear regression (analytical solution and gradient descent)
- [ ] Polynomial regression
- [ ] Ridge, Lasso and Elastic Net
- [ ] Logistic and softmax regression (review existing softmax)

### Phase 2 — Distance and probability
- [ ] KNN (review existing implementation)
- [ ] Naive Bayes (review existing implementation)
- [ ] Gaussian mixture models

### Phase 3 — Trees and ensembles
- [ ] Decision trees (review existing implementation)
- [ ] Random forests
- [ ] AdaBoost
- [ ] Gradient boosting
- [ ] XGBoost, LightGBM and CatBoost

### Phase 4 — Margins and dimensionality
- [ ] SVM and SVR
- [ ] PCA and SVD
- [ ] LDA and QDA

### Phase 5 — Unsupervised learning
- [ ] K-means and K-medoids
- [ ] Hierarchical clustering
- [ ] DBSCAN and HDBSCAN
- [ ] Isolation Forest and Local Outlier Factor
- [ ] Apriori and FP-Growth

### Phase 6 — Advanced classical ML
- [ ] Time series (ARIMA, SARIMA, Holt-Winters)
- [ ] Semi-supervised learning (self-training, label propagation)
- [ ] Tabular reinforcement learning (Q-learning, SARSA)

## Dataset ladder
| Dataset | Approximate rows | Purpose |
|---|---:|---|
| Synthetic | 10–1,000 initially | Controlled experiments |
| Iris | 150 | Classification, clustering |
| sklearn Diabetes | 442 | Regression |
| Breast Cancer Wisconsin | 569 | Binary classification |
| Wine Quality (combined) | 6,497 | Regression, classification |
| California Housing | 20,640 | Regression |
| Adult Census | 48,842 | Classification |
| Covertype | 581,012 | Multiclass classification |
| Online Retail II | 1,067,371 | Clustering, association rules |
| HIGGS | 11,000,000 | Binary classification |
| NYC Taxi | Millions | Regression, time series |

Sources: [scikit-learn](https://scikit-learn.org/stable/datasets.html), [UCI](https://archive.ics.uci.edu/), [OpenML](https://www.openml.org/), [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).
Keep large raw datasets out of Git. Record source, license, version, seed and preprocessing. Reuse datasets and splits for fair comparisons.

## Definition of completion (per algorithm)
- [ ] Explain intuition and use cases.
- [ ] Derive equations, assumptions and objective function.
- [ ] Visualize learning and failure modes.
- [ ] Implement from scratch (Python/NumPy).
- [ ] Compare against scikit-learn or appropriate reference library.
- [ ] Run correctness tests and evaluate held-out data.
- [ ] Experiment with hyperparameters, noise, scaling and limitations.
- [ ] Document complexity, results and evidence links.

## Current sprint — Linear regression
| Exercise | Dataset | Status | Evidence |
|---|---|---|---|
| Manual OLS | 10 synthetic rows | Planned | — |
| Analytical solution (stable least squares) | 100 synthetic rows | Planned | — |
| Gradient descent and convergence plots | 1,000 synthetic rows | Planned | — |
| Multiple regression and sklearn comparison | Diabetes | Planned | — |
| Real-world evaluation | California Housing | Planned | — |

Measure MAE, RMSE and R² on held-out data against a mean-prediction baseline.

## Benchmarking
Scale through 100, 1K, 10K, 100K, 1M and 10M rows where practical. Record feature count, training/inference time, peak RAM, metrics, hardware, software versions and seeds. Compare CPU/GPU where supported. Fit preprocessing only on training data; use stratified splits for classification and chronological splits for time series. Keep a fixed test set for scaling where practical.

## Shared progress workflow
Read this file at the start of each session. At the end, update current topic, next action, checklist, evidence and session log. Statuses: Planned, In progress, Implemented, Validated, Completed, Blocked. Existing code does not imply mastery. Never mark unverified work complete. Keep this file on the default branch as the shared tracker.

## Session log
| Date | Work | Status | Next action |
|---|---|---|---|
| 2026-12-08 | Agreed roadmap, dataset ladder and methodology | Plan established | Manual linear regression |
