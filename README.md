# Predicting Term-Deposit Subscription in Bank Telemarketing

**CS-13410 Introduction to Machine Learning | Semester Project | Fall 2026**
The University of Lahore, Department of Computer Science & IT

| Team member | Roll No. |
|---|---|
| Ghania Ali | 70149202 |
| Syed Hassan Irtaza | 70145652 |
| Huda Bhukhari | 70145623 |

## Overview

A Portuguese bank sells term deposits through phone campaigns. Only about 12% of contacted clients subscribe, yet every call costs time and money. This project builds a machine learning model that estimates, before a call is made, how likely a client is to subscribe, so that calls can be prioritised towards likely subscribers.

The project follows one dataset through the full machine learning lifecycle, in five parts. Each part adds a clearly labelled section to a single, evolving Jupyter notebook.

## Repository Contents

| File | What it is |
|---|---|
| `ML_Project_Final.ipynb` | Final integrated notebook (Parts 1–5), with all outputs |
| `ML_Project_Final_Report.pdf` | Final written report (9 pages) |
| `model/term_deposit_model.joblib`, `model/metadata.json` | Final calibrated model and its metadata (threshold, input columns, versions, test scores) |
| `score.py` | Command-line batch scoring of a client CSV with the final model |
| `bank/bank-full.csv` | Dataset (UCI Bank Marketing) |
| `requirements.txt` | Python dependencies |

## Project Status

| Part | Focus | Status |
|---|---|---|
| Part 1 | Data understanding, preprocessing and leakage-free pipeline | Complete |
| Part 2 | Naive Bayes vs decision tree baseline | Complete |
| Part 3 | Ensembles, regularization and hyperparameter optimisation | Complete |
| Part 4 | Neural network, unsupervised learning, interpretability and fairness | Complete |
| Part 5 | Final integration, written report and viva | Complete |

## Dataset

- **Source:** UCI Machine Learning Repository, Bank Marketing (file used: `bank-full.csv`)
- **Size:** 45,211 clients, 16 input features and one target
- **Licence:** CC BY 4.0, with no direct personal identifiers
- **Features:**
  - Numeric: `age`, `balance`, `day`, `campaign`, `pdays`, `previous`
  - Categorical: `job`, `marital`, `education`, `contact`, `month`, `poutcome`
  - Binary: `default`, `housing`, `loan`
- **Target:** `y`, whether the client subscribed to a term deposit (11.7% yes)

## Problem Framing

| Item | Definition |
|---|---|
| Task | Binary classification |
| Primary metrics | ROC-AUC and PR-AUC |
| Decision-level metric | F1 score on the positive ("yes") class |
| Why not accuracy | A model that always predicts "no" would be about 88% accurate while finding no subscribers |

## Part 1: Leakage-Free Preprocessing Pipeline

All preprocessing is built with scikit-learn `Pipeline` and `ColumnTransformer`, so no information from the test set can influence training.

| Issue | Decision |
|---|---|
| Target leakage | `duration` (call length) is removed because it is only known after the call ends |
| Train/test split | Stratified 80/20 split performed before any learned preprocessing; test set held out |
| Missing `contact`, `poutcome` | Kept as their own "unknown" category, since the missingness is meaningful |
| Missing `job`, `education` | Most-frequent imputation |
| Missing numeric values | Median imputation |
| Outliers (`balance`, `campaign`, `previous`) | Clipped at the 1st and 99th percentile, learned from training data only |
| Sentinel value in `pdays` (-1) | `previously_contacted` flag created; `pdays` set to 0 where it was -1 |
| Scaling | `StandardScaler` |
| Categorical encoding | One-hot encoding with `handle_unknown="ignore"` |
| Class imbalance | `class_weight="balanced"` |
| Feature selection | `SelectKBest` (ANOVA F-test, k = 20), refitted inside each cross-validation fold |

### Baseline Results

Stratified 5-fold cross-validation on the training set, using logistic regression as a placeholder estimator to validate the pipeline:

| Metric | Mean | Std |
|---|---|---|
| ROC-AUC | 0.749 | 0.001 |
| PR-AUC | 0.382 | 0.007 |
| F1 (yes class) | 0.356 | 0.005 |

A model with no skill would reach a PR-AUC of about 0.117 (the share of subscribers). The absolute scores are modest by design: the most predictive feature, `duration`, was removed to avoid leakage, so the model only uses information available before the call.

### Exploratory Data Analysis

The notebook contains five visualisations, each with a written finding:

1. Target distribution (class imbalance)
2. Boxplots of skewed numeric features (outliers)
3. Subscription rate by job
4. Share of missing values per column
5. Correlation heatmap of numeric features

## Part 2: Naive Bayes vs Decision Tree Baseline

Part 2 trains and compares probabilistic and tree-based models on the Part 1 data, using the same stratified 5-fold cross-validation folds for every model. The test set remains untouched.

**Models:** Gaussian Naive Bayes, Categorical Naive Bayes (discretised features; natural and uniform class priors), an unrestricted decision tree, a depth-limited decision tree, and a decision tree whose depth is tuned with nested cross-validation, all compared with a majority-class baseline.

**Hand-worked split:** information gain (0.1621 bits) and Gini gain (0.1013) for the split `poutcome == "success"` on a 20-client sample, verified in code and then checked against the root split chosen by scikit-learn on the full training set.

### Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Majority-class baseline | 0.883 | 0.000 | 0.000 | 0.000 | 0.500 | 0.117 |
| Gaussian NB | 0.828 | 0.330 | 0.458 | 0.383 | 0.740 | 0.334 |
| Categorical NB | 0.871 | 0.435 | 0.355 | 0.391 | 0.752 | 0.375 |
| Categorical NB (uniform priors) | 0.725 | 0.243 | 0.637 | 0.352 | 0.752 | 0.375 |
| Decision tree (unlimited depth) | 0.837 | 0.306 | 0.310 | 0.308 | 0.608 | 0.176 |
| Decision tree (max_depth=8) | 0.810 | 0.328 | 0.572 | 0.415 | 0.754 | 0.372 |
| Decision tree (depth tuned, nested CV) | 0.815 | 0.337 | 0.561 | 0.418 | 0.752 | 0.362 |

### Key Findings

- Accuracy is misleading: the majority-class baseline has the highest accuracy (88.3%) while finding no subscribers.
- Categorical NB and the depth-tuned decision tree are effectively tied on ranking quality (ROC-AUC about 0.75, PR-AUC about 0.37); the difference is smaller than the fold-to-fold variation.
- An unrestricted tree overfits badly (training ROC-AUC 1.0, validation about 0.61). Validation performance peaks at a depth of about 8.
- Categorical NB outperforms Gaussian NB because discretisation suits skewed and categorical features.
- The outcome of the previous campaign (`poutcome`) is the strongest signal and is the root split of the tree.
- The tree reaches higher recall and F1 largely through class weighting (a threshold effect); Naive Bayes is faster and more stable, and the tree is easier to explain as rules.

## Part 3: Ensembles, Regularization and Hyperparameter Optimisation

Part 3 tries to improve on the Part 2 ceiling (ROC-AUC about 0.75) with ensembles, regularized linear models and systematic tuning. It uses the same preprocessing and the same cross-validation folds as Part 2, and uses the held-out test set for the first time.

**Models:**
- **Ensembles:** Random Forest (bagging), AdaBoost and XGBoost (boosting), each run with default settings and then tuned.
- **Regularized logistic regression:** Ridge (L2), Lasso (L1) and Elastic Net penalties, trained on all 49 encoded columns.

**Tuning:** random search for the ensembles (15, 12 and 30 settings) and grid search over `C` and `l1_ratio` for the logistic regression (40 settings). Both use an inner stratified 3-fold CV with PR-AUC as the objective.

**Decision thresholds:** chosen to maximise F1 on out-of-fold training predictions, without using the test set.

**Final evaluation:** every model is refitted on the full training set and scored once on the 9,043 held-out test clients. The notebook adds a paired bootstrap and a call-list lift analysis.

### Cross-Validation Results (training set, same 5 folds as Part 2)

| Model | ROC-AUC | PR-AUC | F1 (at 0.5) | Train ROC-AUC |
|---|---|---|---|---|
| Part 2: Decision tree (max_depth=8) | 0.754 | 0.372 | 0.415 | – |
| Random Forest (default) | 0.780 | 0.417 | 0.309 | 1.000 |
| AdaBoost (default) | 0.754 | 0.384 | 0.284 | 0.760 |
| XGBoost (default) | 0.767 | 0.413 | 0.430 | 0.951 |
| Logistic regression (Elastic Net, tuned) | 0.766 | 0.402 | 0.370 | 0.769 |
| AdaBoost (tuned) | 0.789 | 0.425 | 0.306 | 0.807 |
| Random Forest (tuned) | 0.791 | 0.433 | 0.445 | 0.875 |
| **XGBoost (tuned)** | **0.798** | **0.453** | **0.449** | 0.898 |

### Held-Out Test Set Results

| Model | ROC-AUC | PR-AUC | F1 (tuned threshold) | Precision | Recall |
|---|---|---|---|---|---|
| **XGBoost (tuned)** | **0.807** | **0.473** | **0.501** | 0.482 | 0.521 |
| Random Forest (tuned) | 0.800 | 0.442 | 0.473 | 0.444 | 0.507 |
| AdaBoost (tuned) | 0.794 | 0.435 | 0.471 | 0.443 | 0.502 |
| Logistic regression (Elastic Net, tuned) | 0.774 | 0.409 | 0.442 | 0.427 | 0.457 |
| Part 2: Categorical NB | 0.765 | 0.386 | 0.397 | 0.343 | 0.472 |
| Part 2: Decision tree (max_depth=8) | 0.765 | 0.382 | 0.457 | 0.437 | 0.480 |

### Key Findings

- **Tuned XGBoost is the best model**, on both cross-validation and the test set (test ROC-AUC 0.807, PR-AUC 0.473, F1 0.501). A paired bootstrap puts its gain over the Part 2 tree at +0.030 to +0.053 ROC-AUC and +0.073 to +0.108 PR-AUC (95% intervals), so the improvement is not noise.
- **All three ensembles break the Part 2 ceiling.** The test set confirms the cross-validation ranking, so tuning did not overfit the CV folds.
- **Tuning mattered most for boosting.** Default XGBoost overfitted (training ROC-AUC 0.951), and default AdaBoost stumps were too weak. Tuning raised both by more than 0.03 ROC-AUC and shrank the train-validation gap.
- **Ridge, Lasso and Elastic Net score almost the same** (CV PR-AUC about 0.40), because the data are large relative to the number of features. Lasso keeps 42 of 49 columns and drops redundant one-hot levels. The linear model still trails the ensembles, which shows that nonlinear effects and interactions carry real signal.
- **Threshold tuning raised F1 for every model.** Class-weighted models need thresholds above 0.5 (XGBoost about 0.66), and unweighted ones need thresholds below 0.5. At its tuned threshold, about one in two of the clients XGBoost flags actually subscribes (precision 0.482 on the test set), against about one in nine overall.

## Part 4: Neural Network, Unsupervised Learning, Interpretability and Fairness

Part 4 adds a neural network and an unsupervised component, compares the network with tuned XGBoost (the best Part 3 model), and analyses interpretability and fairness.

**Neural network:** a PyTorch multilayer perceptron (49 → 128 → 64 → 32 → 1, ReLU) wrapped as a scikit-learn estimator, so it uses the same preprocessing pipeline and cross-validation folds as every other model. It is trained with a class-weighted loss (`pos_weight`), dropout, AdamW weight decay, and early stopping on validation PR-AUC. Six configurations were compared on a split of the training set; two of them had regularization switched off.

| MLP configuration (selection split) | Epochs | ROC-AUC | PR-AUC |
|---|---|---|---|
| 64-32, no regularization | 100 | 0.769 | 0.404 |
| 64-32, dropout only | 100 | 0.791 | 0.435 |
| 64-32, dropout + weight decay + early stopping | 30 | 0.798 | 0.451 |
| **128-64-32, dropout + weight decay + early stopping** | 27 | 0.798 | **0.456** |

### MLP vs Tuned XGBoost

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC | Test F1 |
|---|---|---|---|---|---|
| **XGBoost (tuned, Part 3)** | **0.798** | **0.453** | **0.807** | **0.473** | **0.501** |
| MLP (PyTorch) | 0.783 | 0.427 | 0.794 | 0.445 | 0.485 |

### Key Findings

- **Regularization is essential for the MLP.** Without it, validation loss rises after about 20 epochs and validation PR-AUC falls from about 0.44 to 0.35 by epoch 100.
- **XGBoost stays the best model.** The MLP is second best on the test set but is behind XGBoost in all five CV folds. The 95% bootstrap interval for the test PR-AUC difference is -0.041 to -0.012. The two models' predictions are highly correlated (0.90).
- **PCA:** 10 of 49 components keep 80% of the variance. PC1 is contact history (`previously_contacted`, `pdays`, `previous`), and the subscription rate rises from 4.5% to 25% across PC1 deciles.
- **k-means** on the client profile (age, balance, job, marital, education, loans) finds three weakly separated segments (silhouette 0.18): older married clients, affluent professionals (highest subscription rate, 15.3%) and younger mortgaged clients.
- **SHAP and permutation importance** agree across both models. Month, contact channel, previous outcome and day of the call dominate. These partly reflect campaign timing and the 2008–2010 economic period, so they explain the model rather than client behaviour.
- **Fairness:**
  - Recall differs strongly by age: 45% for ages 30–59 against 85% for 60 and over. Selection rates are 9% against 62%.
  - The gaps are mostly driven by real differences in subscription rates (10% vs 33%). Precision is similar across groups (46–49%).
  - Removing `age` would not help, because `job` (retired) and `balance` act as proxies.
  - We recommend using the model only to prioritise calls, capping calls per client, and monitoring metrics by group.

## Part 5: Final Integration, Deployment and Responsible Use

Part 5 consolidates Parts 1–4 into one notebook and report. It also tests the final model under two conditions that a random split hides, packages the model, and adds deployment, monitoring and responsible-use guidance.

**Final model:** tuned XGBoost inside the Part 1 preprocessing pipeline, with isotonic probability calibration.

| Check | Result |
|---|---|
| Held-out test set (random split) | ROC-AUC 0.807, PR-AUC 0.473, F1 0.50; the top 10% of the ranking holds 45% of all subscribers |
| Later campaigns (train on first 80% of rows, test on last 20%) | Subscription rate rises from 6.7% to 31.6%; ROC-AUC falls to 0.676 (logistic regression: 0.689) |
| Feature drift (PSI, earlier vs later) | Major shifts in `month` (1.11), `poutcome` (0.97), `contact` (0.96), `previously_contacted`, `pdays`; client profile stable |
| Calibration (isotonic) | Brier score 0.148 → 0.080; mean predicted probability 0.355 → 0.116 (actual 0.117); 538 expected vs 565 actual subscribers among flagged clients |

**Key findings**
- Random-split scores overstate how the model will do on future campaigns. The most important features are also the ones that drift most, so the model must be retrained on recent campaigns and validated in time order.
- Calibration keeps the ranking and turns the scores into usable probabilities for planning call lists.
- **Deployment:** the model runs as a batch job before each campaign (`score.py`). We monitor input quality, feature drift (PSI), performance once outcomes are known, calibration, and fairness metrics by group, and retrain after each campaign or quarter.
- **Responsible use:** the model only orders calls, with a human in every conversation. It is never used for credit, pricing or denying the product. Safeguards: call caps, extra care for clients aged 60 and over, and fairness reporting by group.

### Scoring new clients

```bash
python score.py clients.csv scored_clients.csv
```

`clients.csv` uses the layout of `bank-full.csv` (separator `;`). The script repeats the Part 1 row-level cleaning and writes each client's probability, call flag and priority rank.

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Ghaniaali/ML-Preprocessing.git
   cd ML-Preprocessing
   ```
2. Install the dependencies (Part 3 adds `scipy` and `xgboost`; Part 4 adds `torch` and `shap`):
   ```bash
   pip install -r requirements.txt
   ```
3. Make sure the dataset is at `bank/bank-full.csv` (included in the repository). The notebook loads it from there.
4. Launch Jupyter and run the notebook from top to bottom:
   ```bash
   jupyter notebook ML_Project_Final.ipynb
   ```

On Google Colab, upload the notebook and `bank-full.csv`, then choose **Runtime → Run all**. XGBoost, PyTorch and SHAP are already installed on Colab. The full notebook takes about 35 minutes; most of that time is spent on the Part 3 hyperparameter searches.

## Limitations

- The dataset is ordered roughly by time, but a stratified random split was used. A deployed model would predict future campaigns from past ones, so a time-based split would be a more realistic evaluation.
- The cross-validation scores of tuned models are slightly optimistic because their settings were chosen on the training set; the held-out test set corrects for this.
- The hyperparameter search budgets were modest, and a Bayesian search (e.g. Optuna) could find better XGBoost settings.
- Class weighting inflates predicted probabilities, so they are not calibrated. Thresholds are tuned for decisions, but calibration is needed before the probabilities are used directly.
- On later campaigns (time-ordered split) the subscription rate rises from 6.7% to 31.6% and ROC-AUC falls to about 0.68, so the model needs regular retraining.
- The strongest predictors (month, contact channel) partly encode when the bank ran its campaigns, and the data come from one Portuguese bank in 2008–2010. Results may not transfer to other periods or customers.
- The fairness analysis covers only age and marital status, and the group of clients aged 60 and over is small (337 test clients), so its estimates are uncertain.

## References

- Moro, S., Cortez, P., & Rita, P. (2014). A data-driven approach to predict the success of bank telemarketing. *Decision Support Systems*, 62, 22-31.
- UCI Machine Learning Repository: Bank Marketing dataset. https://archive.ics.uci.edu/dataset/222/bank+marketing
- Pedregosa et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
- Freund, Y., & Schapire, R. E. (1997). A decision-theoretic generalization of on-line learning and an application to boosting. *Journal of Computer and System Sciences*, 55(1), 119-139.
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189-1232.
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD Conference*, 785-794.
- Hoerl, A. E., & Kennard, R. W. (1970). Ridge regression: Biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55-67.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society, Series B*, 58(1), 267-288.
- Zou, H., & Hastie, T. (2005). Regularization and variable selection via the elastic net. *Journal of the Royal Statistical Society, Series B*, 67(2), 301-320.
- Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine Learning Research*, 13, 281-305.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems 32*.
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research*, 15, 1929-1958.
- Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *International Conference on Learning Representations*.
- Prechelt, L. (1998). Early stopping - but when? In *Neural Networks: Tricks of the Trade*, 55-69. Springer.
- Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Transactions on Information Theory*, 28(2), 129-137.
- Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53-65.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30*.
- Chouldechova, A. (2017). Fair prediction with disparate impact: A study of bias in recidivism prediction instruments. *Big Data*, 5(2), 153-163.
- Hardt, M., Price, E., & Srebro, N. (2016). Equality of opportunity in supervised learning. *Advances in Neural Information Processing Systems 29*.
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems 35*.
- Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. *Proceedings of the 22nd International Conference on Machine Learning*, 625-632.
- Sculley, D., et al. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28*.
- Mitchell, M., et al. (2019). Model cards for model reporting. *Proceedings of the Conference on Fairness, Accountability, and Transparency*, 220-229.

## Acknowledgements

The notebook structure and code were developed with assistance from Claude (Anthropic). The team ran, reviewed and validated all code and results.
