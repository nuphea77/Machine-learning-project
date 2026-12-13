# Online Customer Purchase Prediction

## 1. Project Overview

This project is developed by third-year students at the **Cambodia Academy of Digital Technology (CADT)** for the Fundamentals of Machine Learning course.

The objective is to predict whether an online customer will make a purchase based on their browsing behavior.

Our group consists of five members, with each member responsible for implementing and evaluating a different machine learning algorithm.

The project aims to compare the performance of different machine learning models and identify which approach performs best for online customer purchase prediction.

## 2. Dataset

**Dataset:** Online Shoppers Purchasing Intention Dataset

**Target Variable:** `Revenue`

This is a binary classification problem with two classes:

- `0` = No Purchase
- `1` = Purchase

After removing duplicate records, our dataset contains **12,205 observations**.

### Train-Test Split

| Dataset | Observations | Percentage |
|---|---:|---:|
| Training | 9,764 | 80% |
| Testing | 2,441 | 20% |
| Total | 12,205 | 100% |

The dataset is imbalanced, with approximately 84% of observations belonging to the No Purchase class and 16% belonging to the Purchase class.

## 3. Data Preprocessing

The shared preprocessing notebook includes:

- Data exploration and cleaning
- Removing duplicate records
- Checking missing values
- Analyzing class distribution
- Feature engineering
- Splitting the dataset into training and testing sets
- StandardScaler for numerical features
- BinaryEncoder for categorical features

After preprocessing, the dataset contains **36 input features**.

All group members use the same dataset and train-test split to ensure consistent evaluation.

The SVM uses balanced class weights to address class imbalance without oversampling or undersampling. Each member documents the imbalance-handling strategy used by their own model.

All models use the same shared 36-feature dataset. For the current SVM experiment, encoding and scaling are performed in the shared preprocessing stage, not inside each cross-validation fold. This is a limitation of the current cross-validation estimates; fitting preprocessing separately inside each training fold would reduce the risk of leakage between folds.

## 4. Machine Learning Models

Each member is responsible for implementing, tuning, evaluating, and documenting an individual machine learning model.

| Member | Algorithm | Status |
|---|---|---|
| Thong Nuphea | Support Vector Machine (SVM) | Evaluated |
| Soujin | Logistic Regression | Results to be finalized |
| Po Chanmonyneath | Random Forest | Evaluated |
| Sray Lihor | Gradient Boosting | Results to be confirmed |
| Heang Sokhadanin | Decision Tree | Results to be finalized |

### 4.1 Shared Baseline: Logistic Regression

The group uses an untuned Logistic Regression model as the shared reference for binary classification. This baseline is separate from Soujin's tuned Logistic Regression model.

Its results are stored in `data/reference/baseline_metrics.csv` and used by all members for consistent comparison. Binary encoding remains part of the shared preprocessing; it does not need to be replaced with one-hot encoding.

### 4.2 Support Vector Machine (SVM)

Three kernels were evaluated:

- Linear
- Radial Basis Function (RBF)
- Polynomial

The initial search evaluated 36 hyperparameter combinations (180 cross-validation fits) using **GridSearchCV with 5-fold stratified cross-validation** and F1 scoring. A subsequent experiment compared the initial best RBF model (`C=100`) with `C=200` using the same cross-validation configuration.

| Kernel / configuration | Mean CV F1 |
|---|---:|
| Linear (best initial configuration) | 0.6516 |
| Polynomial (best initial configuration) | 0.6589 |
| RBF (C = 100) | 0.6600 |
| RBF (C = 200) | **0.6618** |

**Selected SVM: RBF kernel (C = 200)**

| Hyperparameter | Value |
|---|---|
| Kernel | `rbf` |
| C | `200` |
| Gamma | `0.001` |
| Class weight | `balanced` |
| CV folds | 5 (stratified, shuffled) |
| CV random state | 42 |
| Scoring | `f1` |

**SVM performance**

| Metric | Score |
|---|---:|
| Training F1 | 0.6745 |
| Cross-validation F1 | 0.6618 |
| Test accuracy | 0.8734 |
| Test precision | 0.5723 |
| Test recall | 0.7565 |
| Test F1 | 0.6516 |
| Test ROC-AUC | 0.9031 |
| Train–test F1 gap | 0.0229 |

The tuned SVM improved test F1 by 0.1201 (12.01 percentage points) over the shared baseline. It achieved higher recall and ROC-AUC, but lower accuracy and precision. This trade-off matters for identifying potential purchasing customers.

The SVM's training and test F1 scores are relatively close, although the cross-validation preprocessing limitation noted above should be considered when interpreting generalization.
### 4.3 Logistic Regression (Taing Soujin)

Logistic Regression is a simple linear classifier. It gives each feature a weight, adds them up, and turns the total into a probability of purchase using the sigmoid function. It is the simplest and most explainable model in our comparison.

Notebook: notebooks/02_soujin_logistic_regression.ipynb
Results: results/soujin_logistic_regression.csv
Saved model: models/soujin_logistic_regression.joblib

Hyperparameter search

The model was tuned with GridSearchCV using 5-fold stratified cross-validation and F1 scoring. The search tested 20 combinations (100 cross-validation fits). The test set was not used for tuning.

| Hyperparameter | Values searched |
|---|---|
| C | 0.01, 0.1, 1, 10, 100 |
| Penalty | l1, l2 |
| Class weight | None, balanced |

Selected model

| Hyperparameter | Value |
|---|---|
| C | 0.01 |
| Penalty | l1 |
| Class weight | balanced |
| Solver | liblinear |
| Max iterations | 1000 |
| CV folds | 5 (stratified, shuffled) |
| CV random state | 42 |
| Scoring | f1 |

Imbalance handling

The model uses class_weight="balanced", so mistakes on the rare Purchase class cost more. No oversampling or undersampling is applied to the shared training data. All five best parameter combinations in the search used balanced class weights.

Logistic Regression performance

| Metric | Baseline (untuned) | Tuned Logistic Regression |
|---|---:|---:|
| Train F1 | 0.5033 | 0.6550 |
| CV F1 | - | 0.6532 |
| Test F1 | 0.5315 | 0.6576 |
| Accuracy | 0.8873 | 0.8767 |
| Precision | 0.7610 | 0.5815 |
| Recall | 0.4084 | 0.7565 |
| ROC-AUC | 0.8913 | 0.9010 |

Confusion matrix on the test set (2,441 sessions):

| | Predicted No Purchase | Predicted Purchase |
|---|---:|---:|
| Actual No Purchase | 1,851 | 208 |
| Actual Purchase | 93 | 289 |

Key findings

- Tuning improved test F1 from 0.5315 to 0.6576. The main gain is recall, which rose from 0.41 to 0.76, because balanced class weights make the model look harder for buyers.
- The cost is lower precision (0.76 to 0.58) and slightly lower accuracy. The model finds about 3 out of 4 real buyers, but about 4 out of 10 predicted buyers do not buy.
- There is no overfitting: train F1 (0.655), CV F1 (0.653) and test F1 (0.658) are almost the same.
- The L1 penalty kept 9 of the 36 features. PageValues is the strongest positive feature, and ExitRates is the strongest negative one.

Strengths and limitations

- Strengths: very fast to train, easy to explain to a manager, and gives purchase probabilities.
- Limitations: it can only learn straight-line relationships, so it may miss feature interactions that tree-based models capture. The Binary Encoding bits are also hard to interpret one by one.

### 4.4 Decision Tree

The Decision Tree model was trained on the shared processed train and test files. Hyperparameter tuning was performed using GridSearchCV with 5-fold Stratified Cross-Validation, and the best setting was chosen by F1-score.

The following hyperparameters were searched:

| Hyperparameter | Values searched |
|---|---|
| max_depth | 2, 3, 4, 5, 6, 8, 10, None |
| min_samples_split | 2, 10, 20, 50 |
| min_samples_leaf | 1, 5, 10, 20 |
| criterion | gini, entropy |
| class_weight | None, balanced |

A total of 512 hyperparameter combinations were evaluated through 2,560 cross-validation fits.

A Decision Tree does not need feature scaling, so the shared processed data was used as it is.

**Best Model: Decision Tree (depth 2)**

Best hyperparameters:

| Hyperparameter | Value |
|---|---|
| Criterion | gini |
| Max Depth | 2 |
| Min Samples Leaf | 1 |
| Min Samples Split | 2 |
| Class Weight | balanced |

**Decision Tree Performance**

| Metric | Score |
|---|---|
| Train F1 | 0.6616 |
| Cross-Validation F1 | 0.6606 |
| Test Accuracy | 87.51% |
| Test Precision | 57.09% |
| Test Recall | 81.15% |
| Test F1 Score | 0.6703 |
| Test ROC-AUC | 0.8784 |
| Training Time | 0.03 seconds |
### 4.5 Gradient Boosting

The search evaluated 32 hyperparameter combinations (160 cross-validation fits) using `GridSearchCV` with 5-fold stratified cross-validation and F1 scoring. Because the Purchase class is rare, balanced sample weights were used when training. The weights were computed inside each fold, and the validation folds were scored without weights.

| Hyperparameter value | Best mean CV F1 |
|---|---:|
| `learning_rate = 0.05` | **0.6713** |
| `learning_rate = 0.10` | 0.6711 |
| `max_depth = 3` | 0.6673 |
| `max_depth = 4` | **0.6713** |
| `n_estimators = 200` | 0.6704 |
| `n_estimators = 300` | **0.6713** |

**Selected Gradient Boosting model**

| Hyperparameter | Value |
|---|---|
| `n_estimators` | `300` |
| `learning_rate` | `0.05` |
| `max_depth` | `4` |
| `subsample` | `0.8` |
| `min_samples_leaf` | `5` |
| Imbalance handling | balanced sample weights |
| CV folds | 5 (stratified, shuffled) |
| CV random state | 42 |
| Scoring | `f1` |

**Gradient Boosting performance**

| Metric | Score |
|---|---:|
| Training F1 | 0.7659 |
| Cross-validation F1 | 0.6713 |
| Test accuracy | 0.8742 |
| Test precision | 0.5696 |
| Test recall | 0.8037 |
| Test F1 | **0.6667** |
| Test ROC-AUC | 0.9300 |
| Train–test F1 gap | 0.0993 |
| Training time (final fit only) | 10.9 seconds |

The tuned Gradient Boosting model improved test F1 by 0.1352 (13.52 percentage points) over the shared baseline (0.5315). It achieved much higher recall (0.8037 vs 0.4084) and ROC-AUC (0.9300 vs 0.8913), but lower accuracy and precision. This trade-off matters for identifying potential purchasing customers, because the model misses fewer real buyers.

The cross-validation F1 (0.6713) and test F1 (0.6667) are very close. The train–test gap of 0.0993 is moderate: the model overfits a little, but it still works well on new data.

The best values are at the edge of the grid (`n_estimators = 300`, `max_depth = 4`, `min_samples_leaf = 5`). With more time, a wider grid could be tested.

### 4.6 Random Forest 

Random Forest builds many decision trees, each trained on a random sample of the training sessions and a random subset of features at every split. The trees vote, and the forest averages their predicted probabilities. It handles non-linear patterns and feature interactions, needs no feature scaling, and gives feature importance.

Notebook: notebooks/02_NEATH_random_forest.ipynb
Results: results/neath_random_forest.csv
Saved model: models/neath_random_forest.joblib

**Hyperparameter search**

The model was tuned with `GridSearchCV` using 5-fold stratified cross-validation and F1 scoring. The search tested 48 combinations (240 cross-validation fits). The test set was not used for tuning.

| Hyperparameter | Values searched |
|---|---|
| n_estimators | 100, 300 |
| max_depth | None, 10, 20 |
| min_samples_split | 2, 10 |
| min_samples_leaf | 1, 4 |
| max_features | sqrt, log2 |

**Selected Random Forest model**

| Hyperparameter | Value |
|---|---|
| n_estimators | `300` |
| max_depth | `20` |
| min_samples_split | `10` |
| min_samples_leaf | `4` |
| max_features | `sqrt` |
| Class weight | `balanced` |
| CV folds | 5 (stratified, shuffled) |
| CV random state | 42 |
| Scoring | `f1` |

**Imbalance handling**

The model uses `class_weight="balanced"`, so mistakes on the rare Purchase class cost more. No oversampling or undersampling is applied.

**Random Forest performance**

| Metric | Score |
|---|---:|
| Training F1 | 0.8420 |
| Cross-validation F1 | 0.6919 |
| Test accuracy | 0.8935 |
| Test precision | 0.6393 |
| Test recall | 0.7330 |
| Test F1 | 0.6829 |
| Test ROC-AUC | 0.9250 |
| Train–test F1 gap | 0.1591 |
| Training time (final fit only) | 4.88 seconds |
Confusion matrix on the test set (2,441 sessions):

| | Predicted No Purchase | Predicted Purchase |
|---|---:|---:|
| Actual No Purchase | 1,901 | 158 |
| Actual Purchase | 102 | 280 |

**Key findings**

- The tuned Random Forest improved test F1 by 0.1514 (15.14 percentage points) over the shared baseline (0.5315). It found 280 of 382 real buyers (recall 0.7330 vs 0.4084) and had higher ROC-AUC (0.9250 vs 0.8913), but lower precision (0.6393 vs 0.7610).
- The train F1 (0.8420) is higher than the test F1 (0.6829), so the model overfits to some degree. However, the cross-validation F1 (0.6919) and test F1 (0.6829) differ by only 0.0089, so performance on new data is stable.
- PageValues is by far the most important feature (0.4310). The next are ExitRates (0.0819), ProductRelated_Duration (0.0676), TotalDuration (0.0584) and ProductRelated (0.0458). The top 5 features hold 68.5% of the total importance. Feature importance shows what the model uses, not what causes a purchase.
- As with the other models, encoding and scaling were done in the shared preprocessing stage, not inside each cross-validation fold, so the cross-validation estimates carry the same limitation described in Section 3.

**Strengths and limitations**

- Strengths: captures non-linear patterns and interactions, stable across cross-validation and test, and gives feature importance and purchase probabilities.
- Limitations: harder to explain than Logistic Regression or a single Decision Tree, slower to train and tune, and it overfits more than the simpler models. The best values sit at the edge of the grid (`min_samples_split`, `n_estimators`), so a wider search could be tested.

## 5. Model Performance Comparison

All models are intended to be evaluated on the same held-out test dataset using accuracy, precision, recall, F1 score, ROC-AUC, and confusion matrices.

| Model | Accuracy | Precision | Recall | Test F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Shared Logistic Regression baseline | 0.8873 | 0.7610 | 0.4084 | 0.5315 | 0.8913 |
| Tuned RBF SVM (C = 200) | 0.8734 | 0.5723 | 0.7565 | 0.6516 | 0.9031 |
| Tuned Logistic Regression* | 0.8767 | 0.5815 | 0.7565 | 0.6576 | Pending |
| Random Forest | 0.8935  | 0.6393  | 0.7330  | 0.6829 | 0.9250 |
| Gradient Boosting | 0.8742 | 0.5696 | 0.8037 | 0.6667 | 0.93 |
| Decision Tree | 0.8751 | 0.5709 | 0.8115 | 0.6703 | 0.8784 |

*Logistic Regression and Decision Tree results are from earlier project records and should be confirmed against the members' final results files before the final comparison. The baseline and SVM values above are from the latest supplied SVM notebook.*

### Final model selection

Because the dataset is imbalanced, F1 score is a useful primary metric for balancing precision and recall. The proposed selection approach is to compare cross-validation F1 scores using consistent validation procedures, assess generalization and business trade-offs, then report held-out test performance. The test set should not be used for repeated hyperparameter tuning.

The final winning model has not yet been selected. After collecting all five models' results, the group will produce a consolidated comparison table and charts, explain the business implications, and prepare the selected model for demonstration.

## 6. Project Structure

```text
Machine-learning-project/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── reference/
│       ├── baseline_metrics.csv
│       ├── neath_random_forest.csv
│       └── nuphea_svm_metrics.csv
│
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_nuphea_svm.ipynb
│   ├── 05_NEATH_random_forest.ipynb
│   └── 06_SokhadaninHEANG_decision_tree.ipynb
│
├── models/
│   ├── nuphea_svm.joblib
│   ├── neath_random_forest.joblib
│   └── soujin_logistic_regression.joblib
│   └── SokhadaninHEANG_decision_tree.joblib
├── app/
│
├── results/
│
├── slides/
│
├── requirements.txt
│
└── README.md
```

The tree lists known project paths and the planned renamed SVM artifact. Additional notebooks and model files may be added as members finalize their work.

## 7. Installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/nuphea77/Machine-learning-project.git
```

### Step 2: Open the Project Folder

```bash
cd Machine-learning-project
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

The requirements file contains the Python libraries needed to run the project.

Group members should update this file when additional libraries are required.

## 8. How to Run the Project

### Shared Preprocessing

Open:

`notebooks/01_eda_preprocessing.ipynb`

This notebook contains the shared data cleaning, exploration, preprocessing, and baseline evaluation.

### 8. Individual Models

Open the notebook corresponding to the machine learning algorithm.

8.1 For SVM:

`notebooks/02_nuphea_svm.ipynb`

The SVM notebook loads the required data directly from GitHub.

Run the shared preprocessing notebook first if the processed files or baseline results need to be regenerated. Run the individual model notebook in order to reproduce hyperparameter tuning, training, and evaluation.

**Note:** The initial SVM grid search involves 180 cross-validation fits, followed by additional fine-tuning. Full training may require considerable computation time.

### Load and test a saved SVM without retraining

Run from the repository root after the updated `nuphea_svm.joblib` file is saved and uploaded.

```python
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

model = joblib.load("models/nuphea_svm.joblib")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Revenue"].astype(int)

predictions = model.predict(X_test)
scores = model.decision_function(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 score:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, scores))

# Predict one customer from the shared test dataset
prediction = model.predict(X_test.iloc[[0]])[0]
print("Prediction:", "Purchase" if prediction == 1 else "No Purchase")
```

For the selected RBF SVM, the expected scores are approximately 0.8734 accuracy, 0.6516 F1, and 0.9031 ROC-AUC.

Joblib stores a trained model for reuse without retraining. The saved SVM pipeline expects the same 36 preprocessed features, in the same order, as the training dataset. To predict from raw customer information in a future application, retain and reuse the fitted binary encoder, scaler, and feature-engineering rules. Only load Joblib files from trusted sources.

8.2 For Decision Tree:

`notebooks/06_SokhadaninHEANG_decision_tree.ipynb`

The Decision Tree notebook loads the shared processed train and test data directly from GitHub.
Run the shared preprocessing notebook first if the processed files or baseline results need to be regenerated. Run the individual model notebook in order to reproduce the baseline comparison, hyperparameter tuning, training, and evaluation.

**Note:** The Decision Tree grid search involves 2,560 cross-validation fits and takes a few minutes. The final tree trains in less than 0.1 second.

### Load and test a saved Decision Tree without retraining

Run from the repository root after the `SokhadaninHEANG_decision_tree.joblib` file is saved and uploaded.

```python
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

model = joblib.load("models/SokhadaninHEANG_decision_tree.joblib")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Revenue"].astype(int)

predictions = model.predict(X_test)
scores = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 score:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, scores))

# Predict one customer from the shared test dataset
prediction = model.predict(X_test.iloc[[0]])[0]
print("Prediction:", "Purchase" if prediction == 1 else "No Purchase")
```

For the selected Decision Tree (depth 2, balanced class weight), the expected scores are approximately 0.8751 accuracy, 0.6703 F1, and 0.8784 ROC-AUC.

Joblib stores a trained model for reuse without retraining. The saved Decision Tree expects the same 36 preprocessed features, in the same order, as the training dataset. To predict from raw customer information in a future application, retain and reuse the fitted binary encoder, scaler, and feature-engineering rules. Only load Joblib files from trusted sources.

8.3 For Gradient Boosting:

`notebooks/04_SRAY_Lihor_gradient_boosting.ipynb`

The Gradient Boosting notebook loads the shared processed train and test data directly from GitHub.
Run the shared preprocessing notebook first if the processed files or baseline results need to be regenerated. Run the individual model notebook in order to reproduce the baseline comparison, hyperparameter tuning, training, and evaluation.

**Note:** The Gradient Boosting grid search involves 160 cross-validation fits (32 combinations × 5 folds) and takes about 15 minutes. The final model trains in about 11 seconds.

### Load and test a saved Gradient Boosting model without retraining

Run from the repository root after the `SRAY_Lihor_gradient_boosting_model.joblib` file is saved and uploaded.

```python
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

model = joblib.load("models/SRAY_Lihor_gradient_boosting_model.joblib")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Revenue"].astype(int)

predictions = model.predict(X_test)
scores = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 score:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, scores))

# Predict one customer from the shared test dataset
prediction = model.predict(X_test.iloc[[0]])[0]
print("Prediction:", "Purchase" if prediction == 1 else "No Purchase")
```

For the selected Gradient Boosting model (300 trees, learning rate 0.05, depth 4, balanced sample weights), the expected scores are approximately 0.8742 accuracy, 0.6667 F1, and 0.9300 ROC-AUC.

Joblib stores a trained model for reuse without retraining. The saved Gradient Boosting model expects the same 36 preprocessed features, in the same order, as the training dataset. To predict from raw customer information in a future application, retain and reuse the fitted binary encoder, scaler, and feature-engineering rules. Only load Joblib files from trusted sources.

8.4 For Random Forest:

`notebooks/02_NEATH_random_forest.ipynb`

The Random Forest notebook loads the shared processed train and test data directly from GitHub. Run the notebook from top to bottom to reproduce the baseline comparison, hyperparameter tuning, training, evaluation, feature importance and results file.

**Note:** The Random Forest grid search involves 240 cross-validation fits (48 combinations × 5 folds) and takes several minutes. The final model trains in about 5 seconds.

### Load and test a saved Random Forest without retraining

Run from the repository root after the `random_forest_model.joblib` file is saved and uploaded.

```python
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

model = joblib.load("models/random_forest_model.joblib")

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Revenue"].astype(int)

predictions = model.predict(X_test)
scores = model.predict_proba(X_test)[:, 1]

print("Accuracy:", accuracy_score(y_test, predictions))
print("F1 score:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, scores))
```

For the selected Random Forest (300 trees, depth 20, balanced class weight), the expected scores are approximately 0.8935 accuracy, 0.6829 F1, and 0.9250 ROC-AUC. The saved model expects the same 36 preprocessed features, in the same order, as the training dataset.
## 9. Team Members and Contributions

| Member | Responsibilities |
|---|---|
| Thong Nuphea | Group Leader, SVM Implementation, Hyperparameter Tuning, Model Evaluation |
| Soujin | Logistic Regression Implementation and Evaluation |
| Po Chanmonyneath | Random Forest Implementation and Evaluation |
| Sray Lihor | Gradient Boosting Implementation, Data Cleaning, Feature Engineering, Preprocessing |
| Heang Sokhadanin | Decision Tree Implementation, Train and Test split, preprocessing |

Each member is responsible for developing, testing, and documenting their assigned machine learning model.

## 10. Course Information

**Course:** Fundamentals of Machine Learning

**Institution:** Cambodia Academy of Digital Technology (CADT)

**Instructor:** Mr. HIM Soklong

**Project Type:** Group Machine Learning Project

**Group Size:** 5 Members
