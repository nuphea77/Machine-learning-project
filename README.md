# Online Customer Purchase Prediction

## 1. Project Overview

This project is developed by third-year students at the **Cambodia Academy of Digital Technology (CADT)** for the Fundamentals of Machine Learning course.

The objective is to predict whether an online customer will make a purchase based on their browsing behavior.

Our group consists of five members, with each member responsible for implementing and evaluating a different machine learning algorithm.

The project compares five supervised classification algorithms and selects the best model for an interactive demonstration called **CartSense**.

**Business question:** Can an e-commerce business use a customer's browsing behavior to identify sessions likely to result in a purchase and support decisions about customer engagement and conversion?

The application is a decision-support prototype, not a live customer tracking or automated marketing system.

## 2. Dataset

**Dataset:** Online Shoppers Purchasing Intention Dataset  
**Original public source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)  
**Project dataset:** [`data/raw/online_shoppers_intention.csv`](data/raw/online_shoppers_intention.csv)  
**Original input features:** 17 (excluding the target)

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

Two features are derived from the original input: `TotalPages` (the sum of the three page counts) and `TotalDuration` (the sum of the three page durations). The 17 raw features become 19 after feature engineering and **36 input features** after scaling and encoding. The train-test split is stratified, with `random_state=42`. The scaler and encoder are fitted on the training set and used to transform both training and test data.

All group members use the same dataset and train-test split to ensure consistent evaluation.

The SVM uses balanced class weights to address class imbalance without oversampling or undersampling. Each member documents the imbalance-handling strategy used by their own model.

All models use the same shared 36-feature dataset. Encoding and scaling are fitted on the full training split before cross-validation, rather than separately within each cross-validation fold. This protects the held-out test set from fitting those transformations but can introduce leakage between cross-validation training and validation folds. A future improvement is to put the preprocessing steps inside each cross-validation pipeline.

## 4. Machine Learning Models

Each member is responsible for implementing, tuning, evaluating, and documenting an individual machine learning model.

| Member | Algorithm | Status |
|---|---|---|
| Thong Nuphea | Support Vector Machine (SVM) | Evaluated |
| Soujin | Logistic Regression | Evaluated |
| Po Chanmonyneath | Random Forest | Evaluated; recommended |
| Sray Lihor | Gradient Boosting | Evaluated |
| Heang Sokhadanin | Decision Tree | Evaluated |

### 4.1 Shared Baseline: Logistic Regression

The group uses an untuned Logistic Regression model as the shared reference for binary classification. This baseline is separate from Soujin's tuned Logistic Regression model.

Its results are stored in `data/reference/baseline_metrics.csv` and used by all members for consistent comparison.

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

Notebook: `notebooks/03_soujin_logistic_regression.ipynb`
Results: `data/reference/soujin_logistic_regression .csv`
Saved model: `models/soujin_logistic_regression.joblib`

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
- There is no substantial train–validation F1 gap in the reported results: train F1 (0.655), CV F1 (0.653) and test F1 (0.658) are almost the same.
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
| CV folds | 5 (stratified, shuffled) |
| CV random state | 42 |
| Scoring | `f1` |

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

The cross-validation F1 (0.6713) and test F1 (0.6667) are very close. The train–test gap of 0.0993 is moderate: the model overfits a little, although the reported CV and held-out test scores are close.

The best values are at the edge of the grid (`n_estimators = 300`, `max_depth = 4`, `min_samples_leaf = 5`). With more time, a wider grid could be tested.

### 4.6 Random Forest

Random Forest builds many decision trees, each trained on a random sample of the training sessions and a random subset of features at every split. The trees vote, and the forest averages their predicted probabilities. It handles non-linear patterns and feature interactions, needs no feature scaling, and gives feature importance.

Notebook: `notebooks/05_NEATH_random_forest.ipynb`
Results: `data/reference/neath_random_forest.csv`
Saved model: `models/neath_random_forest.joblib` (individual model); `models/best_model.joblib` (deployment pipeline)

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
- The train F1 (0.8420) is higher than the test F1 (0.6829), so the model overfits to some degree. However, the cross-validation F1 (0.6919) and test F1 (0.6829) differ by only 0.0089, so the observed cross-validation and held-out test scores are close. This does not guarantee performance on future stores or customers.
- PageValues is by far the most important feature (0.4310). The next are ExitRates (0.0819), ProductRelated_Duration (0.0676), TotalDuration (0.0584) and ProductRelated (0.0458). The top 5 features hold 68.5% of the total importance. Feature importance shows what the model uses, not what causes a purchase.
- As with the other models, encoding and scaling were done in the shared preprocessing stage, not inside each cross-validation fold, so the cross-validation estimates carry the same limitation described in Section 3.

**Strengths and limitations**

- Strengths: captures non-linear patterns and interactions, stable across cross-validation and test, and gives feature importance and purchase probabilities.
- Limitations: harder to explain than Logistic Regression or a single Decision Tree, slower to train and tune, and it overfits more than the simpler models. Some selected values sit at the edge of the grid (`min_samples_split`, `min_samples_leaf`, `n_estimators`), so a wider search could be tested.

## 5. Model Performance Comparison

All five tuned models use the same held-out test dataset and 5-fold stratified cross-validation with F1-score for model selection. F1 is the primary metric because the purchase class is the minority class and accuracy alone can be misleading.

The shared comparison notebook is [`notebooks/07_model_comparison.ipynb`](notebooks/07_model_comparison.ipynb). It loads the results CSVs from `data/reference/` and consolidates the evaluation metrics.

| Model | Train F1 | CV F1 | Test F1 | Accuracy | Precision | Recall | ROC-AUC | Final fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Shared Logistic Regression baseline | 0.5033 | — | 0.5315 | 0.8873 | 0.7610 | 0.4084 | 0.8913 | — |
| Tuned RBF SVM | 0.6745 | 0.6618 | 0.6516 | 0.8734 | 0.5723 | 0.7565 | 0.9031 | 5.6949 |
| Tuned Logistic Regression | 0.6550 | 0.6532 | 0.6576 | 0.8767 | 0.5815 | 0.7565 | 0.9010 | 0.0450 |
| Decision Tree | 0.6616 | 0.6606 | 0.6703 | 0.8751 | 0.5709 | **0.8115** | 0.8784 | 0.0338 |
| **Random Forest** | 0.8420 | **0.6919** | **0.6829** | **0.8935** | **0.6393** | 0.7330 | 0.9250 | 4.8782 |
| Gradient Boosting | 0.7659 | 0.6713 | 0.6667 | 0.8742 | 0.5696 | 0.8037 | **0.9300** | 10.9333 |

Bold metrics indicate the highest value among the five tuned models. The shared baseline has the highest precision overall, but substantially lower recall and F1. Training times measure the final model fit only, not the full hyperparameter search. Since the models were timed in individual environments, these times are indicative rather than a controlled speed benchmark.

### 5.1 Final model selection

**Random Forest** is the recommended model because it achieves the highest mean cross-validation F1-score (0.6919). Its held-out test F1-score (0.6829) and accuracy (89.35%) are also the highest among the compared models. Its test F1 improves by 0.1514 (15.14 percentage points) over the shared baseline.

Random Forest correctly identifies 280 of the 382 actual purchase sessions in the test set. It misses 102 actual purchasers and incorrectly predicts purchase for 158 non-purchase sessions. This is a useful balance for identifying potential customers, although it is not error-free.

Decision Tree offers higher recall, which may suit a business that wants to miss as few potential purchasers as possible. Gradient Boosting has the highest ROC-AUC, which indicates stronger ranking performance across thresholds. Random Forest is selected based on the agreed CV F1 criterion rather than tuning or selecting repeatedly on the test set.

The Random Forest train–CV F1 gap is approximately 0.1501 and the train–test gap is 0.1591, showing some overfitting. This is an important trade-off of the selected model.

### 5.2 Business interpretation and feature importance

The most important Random Forest feature is `PageValues`, followed by `ExitRates`, `ProductRelated_Duration`, `TotalDuration`, and `ProductRelated`. These features help the model distinguish sessions, but their importance does not demonstrate causation. Logistic Regression coefficients and the simpler Decision Tree offer complementary interpretability.

A business could use the predicted purchase intention to prioritize customer engagement and relevant product suggestions. The effectiveness of any such action should be validated through real business experiments.

## 6. Project Structure

```text
Machine-learning-project/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── online_shoppers_intention.csv
│   ├── processed/
│   │   ├── X_train.csv
│   │   ├── X_test.csv
│   │   ├── y_train.csv
│   │   └── y_test.csv
│   └── reference/
│       ├── baseline_metrics.csv
│       ├── nuphea_svm_metrics.csv
│       ├── soujin_logistic_regression .csv
│       ├── neath_random_forest.csv
│       ├── SRAY_Lihor_gradient_boosting .csv
│       └── SokhadaninHEANG_decision_tree.csv
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_nuphea_svm.ipynb
│   ├── 03_soujin_logistic_regression.ipynb
│   ├── 04_SRAY_Lihor_gradient_boosting .ipynb
│   ├── 05_NEATH_random_forest.ipynb
│   ├── 06_SokhadaninHEANG_decision_tree.ipynb
│   ├── 07_model_comparison.ipynb
│   └── 08_gradio_deployment_demo.ipynb
├── models/
│   ├── nuphea_svm.joblib
│   ├── soujin_logistic_regression.joblib
│   ├── SRAY_Lihor_gradient_boosting_model.joblib
│   ├── neath_random_forest.joblib
│   ├── SokhadaninHEANG_decision_tree.joblib
│   └── best_model.joblib
├── app/
│   ├── __init__.py
│   ├── app.py
│   ├── config.json
│   ├── preprocessing.py
│   └── cartsense-demo.png
├── results/
└── slides/
```

The comparison notebook currently reads the six CSVs in `data/reference/` (the shared baseline and five individual models). The `results/` folder is reserved for the submission structure specified in the project instructions; if the files are relocated, the export paths and comparison notebook must be updated together. The tree includes the README screenshot, which should be uploaded to `app/cartsense-demo.png` with this README. Placeholder `.gitkeep` files are omitted for clarity. Presentation slides will be added to `slides/`.

## 7. Installation

The project was developed in Google Colab using Python 3. A fresh local installation has not yet been independently verified; use the same Python minor version as the deployment notebook's runtime when possible. The package versions used for deployment are recorded in `requirements.txt`.

Clone the repository and enter the project folder:

```bash
git clone https://github.com/nuphea77/Machine-learning-project.git
cd Machine-learning-project
```

Creating a separate Python virtual environment is recommended:

```bash
python -m venv .venv
```

Activate it on Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the shared dependencies:

```bash
python -m pip install -r requirements.txt
```
**Development environment:** Python 3.13.18 (Google Colab)

The requirements file lists the main external libraries for EDA, the five individual models, model comparison and CartSense. Python standard-library modules do not require separate installation. The notebooks were designed for Google Colab; some contain Colab-specific download or installation cells that may need adaptation for other notebook environments. Use the recorded dependency versions when loading the saved pipeline.
### Local Environment Verification

The CartSense application was successfully tested on Windows
using Python 3.13 in a virtual environment.

The following were verified:

- Successful installation of the required libraries.
- Successful loading of the saved Random Forest pipeline.
- Customer A and Customer B predictions.
- Manual customer input and prediction.
- Clear Form functionality.
- Application execution without Google Colab or model retraining.

The application can be launched using:

    python app/app.py

## 8. How to Run the Project

Open the notebooks in Google Colab. Run the shared preprocessing notebook first if the processed datasets or baseline metrics need regeneration. Then run the individual model notebooks to reproduce training and evaluation, followed by the comparison and deployment notebooks.

| Notebook | Purpose |
|---|---|
| [`01_eda_preprocessing.ipynb`](notebooks/01_eda_preprocessing.ipynb) | EDA, cleaning, feature engineering, split, scaling, encoding and baseline |
| [`02_nuphea_svm.ipynb`](notebooks/02_nuphea_svm.ipynb) | SVM training, tuning and evaluation |
| [`03_soujin_logistic_regression.ipynb`](notebooks/03_soujin_logistic_regression.ipynb) | Logistic Regression training, tuning and evaluation |
| [`04_SRAY_Lihor_gradient_boosting .ipynb`](notebooks/04_SRAY_Lihor_gradient_boosting%20.ipynb) | Gradient Boosting training, tuning and evaluation |
| [`05_NEATH_random_forest.ipynb`](notebooks/05_NEATH_random_forest.ipynb) | Random Forest training, tuning, evaluation and feature importance |
| [`06_SokhadaninHEANG_decision_tree.ipynb`](notebooks/06_SokhadaninHEANG_decision_tree.ipynb) | Decision Tree training, tuning and evaluation |
| [`07_model_comparison.ipynb`](notebooks/07_model_comparison.ipynb) | Consolidated model comparison and recommendation |
| [`08_gradio_deployment_demo.ipynb`](notebooks/08_gradio_deployment_demo.ipynb) | Saved pipeline, CartSense interface, testing and deployment |

Full hyperparameter searches may take several minutes or longer. Running the deployed app does **not** require repeating training or executing the notebooks.

### 8.1 Load and evaluate individual saved models without retraining

The individual model artifacts expect the 36 already preprocessed features, in the same order used for training. Run the following example from the repository root. Change `model_path` to the artifact of the model you want to evaluate.

```python
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

model_path = "models/random_forest.joblib"
model = joblib.load(model_path)

X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Revenue"].astype(int)

predictions = model.predict(X_test)
if hasattr(model, "predict_proba"):
    scores = model.predict_proba(X_test)[:, 1]
else:
    scores = model.decision_function(X_test)

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1 score:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, scores))
print("Prediction:", "Purchase" if predictions[0] == 1 else "No Purchase")
```

| Model | Individual saved artifact |
|---|---|
| SVM | `models/nuphea_svm.joblib` |
| Logistic Regression | `models/soujin_logistic_regression.joblib` |
| Gradient Boosting | `models/SRAY_Lihor_gradient_boosting_model.joblib` |
| Random Forest | `models/random_forest.joblib` |
| Decision Tree | `models/SokhadaninHEANG_decision_tree.joblib` |

`models/best_model.joblib` is different: it includes fitted preprocessing and expects the **17 raw input features**, not the already transformed 36 features. Only load Joblib files from trusted sources.

## 9. Team Members and Contributions

| Name | GitHub username | Algorithm | Notebook | Shared tasks |
|---|---|---|---|---|
| Thong Nuphea | [nuphea77](https://github.com/nuphea77) | SVM | `02_nuphea_svm.ipynb` | Group leader, model comparison, CartSense development and deployment, repository documentation |
| Taing Soujin | [soujin21](https://github.com/soujin21) | Logistic Regression | `03_soujin_logistic_regression.ipynb` | Individual model implementation and evaluation; contributions to shared comparison through model results |
| Po Chanmonyneath | [riri-debug](https://github.com/riri-debug) | Random Forest | `05_NEATH_random_forest.ipynb` | Individual model implementation and evaluation; selected model for deployment |
| Sray Lihor | [Tora12330](https://github.com/Tora12330) | Gradient Boosting | `04_SRAY_Lihor_gradient_boosting .ipynb` | Data cleaning, feature engineering and preprocessing |
| Heang Sokhadanin | [Heangsokhadanin](https://github.com/Heangsokhadanin) | Decision Tree | `06_SokhadaninHEANG_decision_tree.ipynb` | Train-test split and preprocessing |

Each member is responsible for developing, tuning, evaluating and documenting their assigned algorithm. The team shares the dataset, baseline, model comparison and final application.

## 10. Course Information

**Course:** Fundamentals of Machine Learning  
**Institution:** Cambodia Academy of Digital Technology (CADT)  
**Instructor:** Mr. HIM Soklong  
**Project Type:** Group Machine Learning Project  
**Group Size:** 5 members

## 11. CartSense — Gradio Demo Application

**CartSense** combines “Cart” (online shopping) and “Sense” (understanding purchase intention). It is a web-based demonstration of our selected Random Forest model. It allows users to enter a customer session's 17 original features or load a sample session and receive a prediction, estimated purchase probability and a rule-based business recommendation.

![CartSense application displaying a predicted purchase intention and business recommendation](app/cartsense-demo.png)

### 11.1 Run the application

After cloning the repository and installing the dependencies in Section 7, run this command from the project root:

```bash
python app/app.py
```

Open the local URL printed by Gradio in your browser. There is no need to train the model, run Colab, or open a notebook first. For a live presentation, the notebook can also launch a temporary Gradio share link.

### 11.2 How it works

```text
Customer session (17 raw features)
                ↓
Gradio interface (app/app.py)
                ↓
Saved pipeline (models/best_model.joblib)
                ↓
Feature engineering (17 → 19 features)
                ↓
Fitted scaling and binary encoding (19 → 36 features)
                ↓
Trained Random Forest
                ↓
Purchase / No Purchase + estimated purchase probability
                ↓
Rule-based business recommendation displayed in Gradio
```

| Deployment file | Responsibility |
|---|---|
| `app/app.py` | Loads the saved pipeline, receives inputs and displays results |
| `app/preprocessing.py` | Custom feature-engineering and preprocessing function referenced by the pipeline |
| `app/config.json` | Stores input features, types, category choices, demo sessions and metrics |
| `app/__init__.py` | Makes the app folder a Python package |
| `models/best_model.joblib` | Stores the trained Random Forest and fitted preprocessing in a scikit-learn pipeline |

Joblib loads the saved pipeline. The pipeline transforms raw customer data and makes predictions. Gradio provides the interface. None of these steps retrains the selected model.

### 11.3 Demo examples and business recommendations

| Demo session | Predicted class | Estimated purchase probability | Suggested action |
|---|---|---:|---|
| Customer A | No Purchase | 7.00% | Improve engagement with helpful content or relevant products |
| Customer B | Purchase | 83.04% | Consider relevant product recommendations and a smooth checkout |

The two example sessions are taken from the original held-out test features (`X_test_raw`). The first suitable session from each predicted class is selected for demonstration. These are model predictions, not necessarily the actual purchase outcomes; the examples do not independently demonstrate model accuracy.

The recommendations are manually defined Python rules based on the predicted class. They are not generated by Random Forest, and the app does not automatically implement them or track customers in real time.

### 11.4 Application verification

The deployment notebook reconstructs the fitted preprocessing using the original training split and verifies that the saved pipeline reproduces the original Random Forest predictions and probabilities on the held-out test data. The pipeline reports the same test accuracy (0.8935), F1 (0.6829) and ROC-AUC (0.9250).

The application was also tested using both demo examples, automated assertions and a separate Python process in Google Colab. The standalone Gradio interface was launched in Colab. Installation and execution on a separate laptop with a fresh environment remain to be verified.

## 12. Limitations and Future Improvements

- **Cross-validation preprocessing:** Scaling and binary encoding were fitted before cross-validation on the training split. Future work should fit these inside each fold to make the CV estimates more rigorous.
- **Overfitting:** Random Forest has higher training F1 than CV and test F1. Additional regularization or a broader training-only search could reduce this gap.
- **Dataset and generalization:** The model is trained on one historical e-commerce dataset. Results may differ for other websites, seasons and customer groups. Features such as `PageValues` must be available at the intended prediction time; their use should be reviewed before real-time deployment.
- **Probabilities:** The app displays estimated model probabilities. Probability calibration has not been independently evaluated; the estimates should not be treated as guaranteed outcomes.
- **Business impact:** The rule-based recommendations have not been tested through real A/B experiments. Future work could connect a consent-aware analytics system and evaluate whether suggested interventions improve conversion.
- **Interpretability and evaluation:** Feature importance is not causal evidence. Additional interpretation and evaluation on new data would improve confidence. The comparison notebook currently includes an AUC comparison chart; a combined ROC-curve plot can further illustrate model behavior across thresholds.
- **Reproducibility:** A clean local installation and the exact Python minor version should be verified and recorded before the final demonstration.

## 13. AI Tools Disclosure

**ChatGPT** was used as an AI assistant to help explain machine learning concepts and code, review and troubleshoot the model-comparison and deployment workflow, assist with CartSense Gradio interface development and testing, and improve project documentation. The application-development prompt is documented in Section 8.2 of [`08_gradio_deployment_demo.ipynb`](notebooks/08_gradio_deployment_demo.ipynb).

Model results are taken from the executed notebooks and saved evaluation CSV files, not generated by AI. Each team member is responsible for reviewing and understanding their submitted work. Any additional AI tools used by individual members should be disclosed here before final submission.
