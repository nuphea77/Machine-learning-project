# Online Customer Purchase Prediction

**Fundamentals of Machine Learning · Group 3 · Cambodia Academy of Digital Technology (CADT)**

An end-to-end machine learning project comparing five supervised classification algorithms to predict whether an online shopping session will result in a purchase. The recommended model, **Random Forest**, is selected based on the highest Test F1-score (0.6829) and deployed in an interactive Gradio application called **CartSense**.

| Recommended model | Test F1 (primary) | Cross-validation F1 | Test accuracy | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | **0.6829** | **0.6919** | **89.35%** | **0.9250** |

## Contents

- [1. Business problem and objectives](#1-business-problem-and-objectives)
- [2. CartSense demo and quick start](#2-cartsense-demo-and-quick-start)
- [3. Dataset and EDA](#3-dataset-and-eda)
- [4. Project pipeline and preprocessing](#4-project-pipeline-and-preprocessing)
- [5. Machine learning models](#5-machine-learning-models)
- [6. Results and model selection](#6-results-and-model-selection)
- [7. Business recommendations](#7-business-recommendations)
- [8. Reproducing the experiments](#8-reproducing-the-experiments)
- [9. Project structure](#9-project-structure)
- [10. Team members and contributions](#10-team-members-and-contributions)
- [11. Limitations and future improvements](#11-limitations-and-future-improvements)
- [12. AI tools disclosure](#12-ai-tools-disclosure)
- [13. Course information](#13-course-information)

## 1. Business problem and objectives

Many e-commerce visitors browse products without completing a purchase. Businesses need to understand which sessions show stronger purchase intention so they can prioritize customer engagement and improve the shopping experience.

**Business question:** Can customer browsing behavior and session characteristics help an e-commerce business predict whether an online shopping session will end in a purchase?

Our objectives are to:

- Explore and prepare one shared customer-session dataset.
- Train and tune five different classification algorithms against an untuned Logistic Regression baseline.
- Compare their performance, generalization, interpretability and training efficiency.
- Recommend the most suitable model using Test F1-score as the primary selection metric.
- Demonstrate the selected model through a web application that makes predictions without retraining.

CartSense is a decision-support prototype, not an automated marketing or live customer-tracking system.

## 2. CartSense demo and quick start

**CartSense** combines *Cart* (online shopping) and *Sense* (understanding purchase intention). Users can enter customer-session information manually or select one of two sample sessions. The app returns the predicted class, estimated purchase probability and a simple business recommendation.

![CartSense dashboard showing a purchase prediction and estimated probability](assets/cartsense-demo.png)

### 2.1 Installation

**Development environment:** Google Colab, Python 3.13.18 (recorded by the team).  
**Local deployment:** Successfully tested on Windows with Python 3.13 in a virtual environment.  
**Recommended:** Python 3.13 and Git. Package versions are recorded in [`requirements.txt`](requirements.txt).

Clone the repository:

```bash
git clone https://github.com/nuphea77/Machine-learning-project.git
cd Machine-learning-project
```

On Windows (PowerShell), create and activate a separate environment:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, with Python 3.13 installed:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2.2 Run the application

After the one-time installation, run the application from the repository root:

```bash
python app/app.py
```

Open the local address printed in the terminal (normally `http://127.0.0.1:7860`). Keep the terminal running while using the app. Press `Ctrl+C` to stop the server.

**No notebooks or model retraining are required.** The standalone application loads the fitted preprocessing and trained Random Forest from [`models/best_model.joblib`](models/best_model.joblib).

If Windows blocks activation, the app can also be run with the virtual environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe app/app.py
```

A temporary Gradio sharing link may be used for remote demonstrations, but it requires the host computer and application to remain online. Permanent web hosting is not required for the project.

### 2.3 Demonstration examples

| Customer session | Predicted class | Estimated purchase probability | Suggested action |
|---|---|---:|---|
| Customer A — Browsing | No Purchase | 7.00% | Improve engagement with helpful content or relevant products |
| Customer B — Purchase intent | Purchase | 83.04% | Consider relevant product recommendations and a smooth checkout |

These are real session records selected from the held-out raw test features, one suitable example from each predicted class. They are demonstrations of model behavior, not independent evidence of prediction accuracy. The probabilities are model estimates, not guarantees.

The interface provides dropdowns, checkboxes, number inputs and sliders. Page counts are non-negative whole numbers; browsing durations are non-negative seconds; Bounce Rate, Exit Rate and Special Day Proximity are restricted to 0–1 (for example, 0.04 represents 4%). The current standalone app includes a header visibility fix for light mode and input labels describing these ranges.

### 2.4 How deployment works

```text
Customer session (17 raw input features)
                 ↓
Gradio interface (app/app.py)
                 ↓
Saved scikit-learn pipeline (models/best_model.joblib)
                 ↓
Feature engineering (17 → 19 features)
                 ↓
Fitted StandardScaler and BinaryEncoder (19 → 36 features)
                 ↓
Trained Random Forest
                 ↓
Predicted class + estimated purchase probability
                 ↓
Rule-based business recommendation
```

| File | Responsibility |
|---|---|
| [`app/app.py`](app/app.py) | Standalone Gradio interface, predictions and presentation of results |
| [`app/preprocessing.py`](app/preprocessing.py) | Feature engineering and transformation function referenced by the saved pipeline |
| [`app/config.json`](app/config.json) | Raw feature names, data types, category choices, example sessions and evaluation metrics |
| `app/__init__.py` | Identifies the app directory as a Python package |
| `models/best_model.joblib` | Fitted preprocessing and trained Random Forest in a scikit-learn Pipeline |

The deployment notebook verifies that the reconstructed preprocessing reproduces the shared processed features and that the saved pipeline reproduces the original model's test predictions and probabilities. The app has been tested in Google Colab and launched and tested locally on Windows, including the sample predictions, manual inputs and clear form. The recommendations are manually defined Python rules based on the predicted class; they are not learned by Random Forest.

## 3. Dataset and EDA

**Dataset:** Online Shoppers Purchasing Intention Dataset  
**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)  
**Local file:** [`data/raw/online_shoppers_intention.csv`](data/raw/online_shoppers_intention.csv)  
**ML task:** Supervised binary classification  
**Target:** `Revenue` (`0` = No Purchase; `1` = Purchase)

| Dataset characteristic | Value |
|---|---:|
| Original sessions | 12,330 |
| Duplicate rows removed | 125 |
| Sessions after cleaning | 12,205 |
| Missing values | 0 |
| Original input features | 17 |
| Engineered input features | 19 |
| Final processed features | 36 |
| Training sessions (80%) | 9,764 |
| Testing sessions (20%) | 2,441 |

The target is imbalanced: approximately 84% of sessions do not end in a purchase and 16% do. Accuracy alone can therefore be misleading; an always-No-Purchase classifier could achieve approximately 84% accuracy while identifying no buyers.

### Feature groups

| Group | Features |
|---|---|
| Browsing behavior | `Administrative`, `Administrative_Duration`, `Informational`, `Informational_Duration`, `ProductRelated`, `ProductRelated_Duration` |
| Website engagement | `BounceRates`, `ExitRates`, `PageValues`, `SpecialDay` |
| Customer/session information | `Month`, `VisitorType`, `Weekend`, `OperatingSystems`, `Browser`, `Region`, `TrafficType` |

The exploratory analysis examines class distribution, purchase patterns by visitor type and month, and other customer-session relationships. The observed variation in purchase rates suggests that engagement and campaign timing are worth investigating; these historical relationships do not establish causation.

See [`01_eda_preprocessing.ipynb`](notebooks/01_eda_preprocessing.ipynb) for the dataset exploration, charts and shared baseline.

## 4. Project pipeline and preprocessing

| Stage | Activity | Technology |
|---|---|---|
| 1. Data collection | Obtain the shared dataset | UCI, CSV, GitHub |
| 2. Data cleaning | Check missing values and remove duplicates | Python, pandas |
| 3. EDA | Explore distributions and purchase patterns | pandas, Matplotlib, Seaborn |
| 4. Feature engineering | Create `TotalPages` and `TotalDuration` | pandas |
| 5. Train-test split | Stratified 80/20 split, `random_state=42` | scikit-learn |
| 6. Preprocessing | Standardize numeric features and binary-encode categorical features | StandardScaler, BinaryEncoder |
| 7. Training and tuning | Train the baseline and five algorithms; tune with cross-validation | scikit-learn, GridSearchCV |
| 8. Evaluation | Rank the final models by Test F1; compare accuracy, precision, recall, ROC-AUC and training time | scikit-learn, Matplotlib, Seaborn |
| 9. Deployment | Save the selected fitted pipeline and build CartSense | Joblib, Gradio |

Google Colab was used for notebook development, GitHub for collaboration and version control, and ChatGPT for assistance as described in Section 12.

### Shared preprocessing

- `TotalPages` = Administrative + Informational + ProductRelated.
- `TotalDuration` = Administrative_Duration + Informational_Duration + ProductRelated_Duration.
- The two derived features increase the input count from 17 to 19.
- The StandardScaler and BinaryEncoder are fitted on the training split and used to transform training and test inputs. The resulting shared dataset has 36 input features.
- All five members use the same stratified train-test split and shared processed feature files.

**Evaluation limitation:** The transformations were fitted on the full training split before cross-validation, rather than independently inside each fold. Although they were not fitted on the held-out test split, this can introduce preprocessing leakage between CV training and validation folds. The reported CV results should be interpreted with that limitation.

## 5. Machine learning models

The five tuned algorithms use 5-fold stratified cross-validation with shuffling, `random_state=42`, and F1 scoring. The positive class is Purchase. Balanced class weights are used for SVM, Logistic Regression, Decision Tree and Random Forest; Gradient Boosting uses balanced sample weights.

Cross-validation F1 is used for hyperparameter tuning within each model and for analyzing generalization. Test F1 is the primary metric for comparing the five final tuned models and selecting the model for deployment.

### 5.1 Shared baseline — Logistic Regression

An untuned Logistic Regression (`max_iter=1000`, `random_state=42`) provides the reference point for every member. It achieves test accuracy of 0.8873, but recall of only 0.4084 and test F1 of 0.5315. This demonstrates why the group prioritizes F1 over accuracy alone.

Results: [`baseline_metrics.csv`](results/baseline_metrics.csv).

### 5.2 Support Vector Machine (SVM) — Thong Nuphea

SVM learns a decision boundary that separates purchasing from non-purchasing sessions. Linear, polynomial and RBF kernels were tested. It can capture nonlinear patterns, but kernel selection and tuning can be computationally expensive and the model is less interpretable than a shallow tree.

The initial grid tested 36 parameter combinations (180 CV fits), followed by an RBF comparison between `C=100` and `C=200`.

| Kernel/configuration | Mean CV F1 |
|---|---:|
| Linear (best initial configuration) | 0.6516 |
| Polynomial (best initial configuration) | 0.6589 |
| RBF, C=100 | 0.6600 |
| RBF, C=200 | **0.6618** |

**Selected parameters:** `kernel='rbf'`, `C=200`, `gamma=0.001`, `class_weight='balanced'`.

The tuned SVM improves test F1 by 0.1201 over the baseline, with much higher recall and a relatively small train–CV F1 gap (0.0127).

[Notebook](notebooks/02_nuphea_svm.ipynb) · [Results CSV](results/nuphea_svm_metrics.csv) · [Saved model](models/nuphea_svm.joblib)

### 5.3 Logistic Regression — Taing Soujin

Logistic Regression combines feature weights and converts the resulting score into a probability. It is fast and relatively interpretable but assumes a linear relationship in the log-odds and may miss complex interactions.

The grid tested 20 combinations (100 CV fits) of regularization strength, penalty and class weights.

**Selected parameters:** `C=0.01`, `penalty='l1'`, `class_weight='balanced'`, `solver='liblinear'`, `max_iter=1000`.

The tuned model increases recall from 0.4084 to 0.7565 and test F1 from 0.5315 to 0.6576. The L1 penalty retains 9 of the 36 features; PageValues is the strongest positive feature and ExitRates the strongest negative feature in the reported coefficient analysis. The reported train, CV and test F1 scores are close.

[Notebook](notebooks/03_soujin_logistic_regression.ipynb) · [Results CSV](results/soujin_logistic_regression%20.csv) · [Saved model](models/soujin_logistic_regression.joblib)

### 5.4 Decision Tree — Heang Sokhadanin

A Decision Tree uses a sequence of feature-based rules to classify sessions. It is relatively easy to explain and quick to train. Deeper trees can overfit, so tree complexity is tuned.

The grid tested 512 combinations (2,560 CV fits) across depth, split and leaf sizes, criterion and class weights.

**Selected parameters:** `max_depth=2`, `min_samples_split=2`, `min_samples_leaf=1`, `criterion='gini'`, `class_weight='balanced'`.

Decision Tree achieves the highest test recall (0.8115) among the five tuned models, although its precision and ROC-AUC are lower than Random Forest's. Its train and CV F1 are nearly identical.

[Notebook](notebooks/06_SokhadaninHEANG_decision_tree.ipynb) · [Results CSV](results/SokhadaninHEANG_decision_tree.csv) · [Saved model](models/SokhadaninHEANG_decision_tree.joblib)

### 5.5 Gradient Boosting — Sray Lihor

Gradient Boosting builds trees sequentially to improve on previous predictions. It can capture complex relationships but can overfit and is slower to train than simpler models.

The grid tested 32 combinations (160 CV fits). Balanced sample weights were computed within the training folds to address the class imbalance.

**Selected parameters:** `n_estimators=300`, `learning_rate=0.05`, `max_depth=4`, `subsample=0.8`, `min_samples_leaf=5`.

Gradient Boosting achieves the highest ROC-AUC (0.9300) and strong recall (0.8037). Its train–CV F1 gap of 0.0946 suggests some overfitting.

[Notebook](notebooks/04_SRAY_Lihor_gradient_boosting.ipynb) · [Results CSV](results/SRAY_Lihor_gradient_boosting%20.csv) · [Saved model](models/SRAY_Lihor_gradient_boosting_model.joblib)

### 5.6 Random Forest — Po Chanmonyneath (recommended)

Random Forest combines many decision trees trained using randomized samples and feature subsets. Their predicted probabilities are averaged to classify sessions. It captures nonlinear patterns and feature interactions, but is less interpretable than a single tree and can still overfit.

The grid tested 48 combinations (240 CV fits) across tree count, depth, split size, leaf size and feature selection.

| Selected hyperparameter | Value |
|---|---|
| `n_estimators` | 300 |
| `max_depth` | 20 |
| `min_samples_split` | 10 |
| `min_samples_leaf` | 4 |
| `max_features` | `sqrt` |
| `class_weight` | `balanced` |
| `random_state` | 42 |

Random Forest achieves the highest observed test F1 (the final selection criterion), as well as the highest CV F1 and test accuracy. Its relatively high training F1 also reveals a generalization gap that should be acknowledged.

[Notebook](notebooks/05_NEATH_random_forest.ipynb) · [Results CSV](results/neath_random_forest.csv) · [Saved model](models/neath_random_forest.joblib)

## 6. Results and model selection

The following results are loaded from the six evaluation CSV files in the [`results/`](results/) directory (the shared baseline and all five tuned models). All models are compared on the same 20% test split, which was not used for training or hyperparameter tuning. The final models are ranked by Test F1, following the lecturer's feedback. See [`07_model_comparison.ipynb`](notebooks/07_model_comparison.ipynb) for the consolidated table, F1 comparison, accuracy/precision/recall heatmap, combined ROC curves, AUC comparison, generalization-gap analysis and final-fit timing comparison.

| Model | Train F1 | CV F1 | Test F1 | Accuracy | Precision | Recall | ROC-AUC | Final fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Random Forest** | 0.8420 | **0.6919** | **0.6829** | **0.8935** | **0.6393** | 0.7330 | 0.9250 | 4.0161 |
| Decision Tree | 0.6616 | 0.6606 | 0.6703 | 0.8751 | 0.5709 | **0.8115** | 0.8784 | 0.0338 |
| Gradient Boosting | 0.7659 | 0.6713 | 0.6667 | 0.8742 | 0.5696 | 0.8037 | **0.9300** | 10.9333 |
| Logistic Regression (tuned) | 0.6550 | 0.6532 | 0.6576 | 0.8767 | 0.5815 | 0.7565 | 0.9010 | 0.0450 |
| SVM (RBF) | 0.6745 | 0.6618 | 0.6516 | 0.8734 | 0.5723 | 0.7565 | 0.9031 | 5.6949 |
| Logistic Regression baseline | 0.5033 | — | 0.5315 | 0.8873 | 0.7610 | 0.4084 | 0.8913 | — |

Bold performance values indicate the best scores among the five tuned models. The baseline has the highest precision overall, but low recall. A dash represents an unrecorded metric, not zero. Training times measure the final `.fit()` only, excluding hyperparameter search; individual runtime environments may differ. The table uses the measurements recorded in the current results CSVs, not necessarily the time from a later notebook rerun. For example, a later SVM run recorded 5.8534 seconds while its archived CSV records 5.6949 seconds; predictive metrics are unchanged. These timings are indicative and not a controlled benchmark.

### 6.1 Key findings and trade-offs

- **F1 (primary metric):** All tuned models improve upon the baseline test F1. Random Forest has the highest Test F1 (0.6829), followed by Decision Tree (0.6703) and Gradient Boosting (0.6667). Random Forest also has the highest mean CV F1 (0.6919).
- **Precision and recall:** Random Forest achieves the highest precision among the tuned models (0.6393). Decision Tree has the highest recall (0.8115), which may suit businesses that prioritize missing fewer potential buyers.
- **ROC curves:** Gradient Boosting has the highest AUC (0.9300), followed by Random Forest (0.9250). ROC-AUC measures ranking ability across thresholds, while F1 evaluates the precision–recall balance at the evaluated classification decision threshold.
- **Generalization:** Random Forest shows the largest train–CV F1 gap (0.1501), followed by Gradient Boosting (0.0946). The three simpler models have smaller gaps. These results suggest overfitting rather than proving performance on future datasets.
- **Efficiency:** Decision Tree and Logistic Regression are the quickest final fits. Random Forest has a reasonable reported final-fit time of 4.02 seconds, but is not the fastest model.

### 6.2 Final recommendation — Random Forest

Random Forest is selected for CartSense because it achieves the highest **Test F1-score (0.6829)** among the five tuned models, our primary selection metric. Its test F1 improves by 0.1514 (15.14 percentage points) over the baseline, with test accuracy of 89.35%.

Its confusion matrix on 2,441 test sessions is:

| Actual / Predicted | No Purchase | Purchase |
|---|---:|---:|
| No Purchase | 1,901 (TN) | 158 (FP) |
| Purchase | 102 (FN) | 280 (TP) |

The model identifies 280 of 382 actual purchase sessions and misses 102. It produces 158 false purchase predictions. This is a useful observed trade-off, not a guarantee of future business outcomes.

Although Gradient Boosting has a slightly higher ROC-AUC and Decision Tree has higher recall, neither has a higher Test F1. Random Forest provides the best observed precision–recall balance on the shared test split. Its larger generalization gap remains an important limitation. Since this test split is now used to select the winning model, a separate independent dataset is needed for an unbiased final evaluation of the selected model.

### 6.3 Feature importance and interpretability

The five most important features in the reported Random Forest analysis are:

| Feature | Importance |
|---|---:|
| `PageValues` | 0.4310 |
| `ExitRates` | 0.0819 |
| `ProductRelated_Duration` | 0.0676 |
| `TotalDuration` | 0.0584 |
| `ProductRelated` | 0.0458 |

These features account for approximately 68.5% of the model's reported impurity-based feature importance. They indicate which features the model uses, not what causes a customer to purchase. Logistic Regression coefficients and the shallow Decision Tree offer complementary interpretability.

## 7. Business recommendations

| Recommendation | Potential business benefit |
|---|---|
| Target high-potential customers | Prioritize relevant product suggestions and conversion support |
| Improve customer engagement | Offer helpful content and relevant products to lower-intent visitors |
| Optimize website experience | Improve product navigation and reduce unnecessary checkout friction |
| Plan seasonal campaigns | Investigate months with higher historical purchase rates before planning campaigns |

These recommendations are possible applications of the findings. The project does not measure actual sales uplift, marketing cost savings or the causal effect of interventions. Businesses should validate the actions using appropriate experiments, such as A/B testing.

## 8. Reproducing the experiments

The notebooks were developed in Google Colab. Open them in the order below. Run the EDA notebook to regenerate shared data if needed, then the individual model notebooks, the comparison notebook and the deployment notebook. Existing processed files and saved models can be reused without repeating the hyperparameter searches.

| Notebook | Purpose |
|---|---|
| [01 — EDA and preprocessing](notebooks/01_eda_preprocessing.ipynb) | Cleaning, exploration, feature engineering, split, transformations and baseline |
| [02 — SVM](notebooks/02_nuphea_svm.ipynb) | Model training, kernel comparison, tuning and evaluation |
| [03 — Logistic Regression](notebooks/03_soujin_logistic_regression.ipynb) | Training, tuning and evaluation |
| [04 — Gradient Boosting](notebooks/04_SRAY_Lihor_gradient_boosting.ipynb) | Training, tuning and evaluation |
| [05 — Random Forest](notebooks/05_NEATH_random_forest.ipynb) | Training, tuning, evaluation and feature importance |
| [06 — Decision Tree](notebooks/06_SokhadaninHEANG_decision_tree.ipynb) | Training, tuning and evaluation |
| [07 — Model comparison](notebooks/07_model_comparison.ipynb) | Consolidated metrics, charts including combined ROC curves, and model recommendation |
| [08 — Gradio deployment demo](notebooks/08_gradio_deployment_demo.ipynb) | Pipeline reconstruction, compatibility checks, saved pipeline and notebook-based Gradio demonstration |

The shared dependency versions are listed in `requirements.txt`. Some notebook cells are specific to Colab and may require adaptation for local Jupyter execution. Full hyperparameter searches can take several minutes or longer. The standalone `app/app.py` is the reference implementation for the live demo. Notebook 08 includes the updated interface, application testing and standalone deployment steps.

### Evaluate a saved individual model without retraining

From the repository root, the following example evaluates the original Random Forest artifact on the shared **36-feature processed** test set:

```python
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

model = joblib.load("models/neath_random_forest.joblib")
X_test = pd.read_csv("data/processed/X_test.csv")
y_test = pd.read_csv("data/processed/y_test.csv")["Revenue"].astype(int)

predictions = model.predict(X_test)
scores = (model.predict_proba(X_test)[:, 1]
          if hasattr(model, "predict_proba")
          else model.decision_function(X_test))

print("Accuracy:", accuracy_score(y_test, predictions))
print("Precision:", precision_score(y_test, predictions))
print("Recall:", recall_score(y_test, predictions))
print("F1:", f1_score(y_test, predictions))
print("ROC-AUC:", roc_auc_score(y_test, scores))
```

Expected Random Forest results: accuracy ≈ 0.8935, precision ≈ 0.6393, recall ≈ 0.7330, F1 ≈ 0.6829 and ROC-AUC ≈ 0.9250.

Use the individual artifact paths in Section 9 to evaluate the other models. In contrast, **`models/best_model.joblib` expects 17 raw features** because it already includes the fitted preprocessing. Only load Joblib artifacts from trusted sources.

## 9. Project structure

```text
Machine-learning-project/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   │   └── online_shoppers_intention.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_nuphea_svm.ipynb
│   ├── 03_soujin_logistic_regression.ipynb
│   ├── 04_SRAY_Lihor_gradient_boosting.ipynb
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
│   └── preprocessing.py
├── assets/
│   └── cartsense-demo.png
└── results/
    ├── baseline_metrics.csv
    ├── nuphea_svm_metrics.csv
    ├── soujin_logistic_regression .csv
    ├── neath_random_forest.csv
    ├── SRAY_Lihor_gradient_boosting .csv
    └── SokhadaninHEANG_decision_tree.csv
```

The `results/` directory contains the shared baseline and all five individual model evaluation CSVs used by Notebook 07. It is the authoritative source for the comparison; the previous `data/reference/` directory has been removed. When regenerating evaluation results, update the corresponding CSV in `results/` rather than creating a duplicate file, then rerun Notebook 07 to refresh its tables and charts. The corrected EDA notebook is `01_eda_preprocessing.ipynb`; the diagram lists active project files and omits obsolete duplicates and `.gitkeep` placeholders. The final presentation PDF will be submitted in `slides/`.

## 10. Team members and contributions

| Member | GitHub username | Algorithm | Notebook | Shared tasks |
|---|---|---|---|---|
| Thong Nuphea | [@nuphea77](https://github.com/nuphea77) | SVM | [02](notebooks/02_nuphea_svm.ipynb) | Group coordinator, baseline and evaluation, model comparison, CartSense development and deployment, repository documentation |
| Taing Soujin | [@soujin21](https://github.com/soujin21) | Logistic Regression | [03](notebooks/03_soujin_logistic_regression.ipynb) | EDA, baseline and evaluation |
| Sray Lihor | [@Tora12330](https://github.com/Tora12330) | Gradient Boosting | [04](notebooks/04_SRAY_Lihor_gradient_boosting.ipynb) | Data cleaning, feature engineering and preprocessing |
| Po Chanmonyneath | [@riri-debug](https://github.com/riri-debug) | Random Forest | [05](notebooks/05_NEATH_random_forest.ipynb) | Problem definition and dataset understanding |
| Heang Sokhadanin | [@Heangsokhadanin](https://github.com/Heangsokhadanin) | Decision Tree | [06](notebooks/06_SokhadaninHEANG_decision_tree.ipynb) | Train-test split and preprocessing |

Each member is responsible for implementing, tuning, evaluating and documenting their own model. Shared work includes the dataset, comparison, application and group presentation.

## 11. Limitations and future improvements

| Limitation | Future improvement |
|---|---|
| Imbalanced purchase classes | Compare additional class-imbalance methods using training-only validation and evaluate precision–recall trade-offs |
| Random Forest overfitting | Explore stronger regularization, including shallower trees or larger leaf sizes |
| Preprocessing fitted before cross-validation | Fit preprocessing independently within each training fold using a complete pipeline |
| Test split used for final model selection | Evaluate the selected model on a new independent test dataset; continue tuning hyperparameters using training-only cross-validation |
| One historical e-commerce dataset | Collect newer, more diverse data and evaluate on independent stores or later time periods |
| Manual input and no live website connection | Integrate consent-aware session analytics and ensure every feature is available at prediction time |
| Unverified probability calibration | Assess and, if necessary, calibrate predicted probabilities with separate validation data |
| Rule-based recommendations and unmeasured business impact | Test recommendations through controlled A/B experiments before operational use |

Feature importance is not causal evidence. In particular, the availability and definition of `PageValues` and session-derived features should be reviewed before applying the model to live, unfinished shopping sessions. The current results describe this dataset and evaluation setup, not guaranteed future performance.

## 12. AI tools disclosure

**ChatGPT** assisted with explaining machine learning concepts and Python code, reviewing and troubleshooting model comparison and deployment, drafting and improving the Gradio interface, application testing guidance, and repository documentation. The application-development prompt is documented in Section 8.2 of [`08_gradio_deployment_demo.ipynb`](notebooks/08_gradio_deployment_demo.ipynb).

**Claude (Anthropic)** assisted with drafting and explaining the Random Forest work, as disclosed in the Random Forest notebook.

**Gemini (Google Colab)** assisted with code suggestions,
code explanations, and troubleshooting during notebook
development.

The reported metrics come from the executed notebooks and evaluation CSV files, not from AI-generated estimates. The team is responsible for checking its code, interpreting results and explaining the submitted work. Any additional AI tools used by individual members should be disclosed with their actual purposes.

## 13. Course information

| Item | Details |
|---|---|
| Institution | Cambodia Academy of Digital Technology (CADT) |
| Course | Fundamentals of Machine Learning |
| Lecturer | Mr. HIM Soklong |
| Group | Group 3 — five members |
| Project | Online Customer Purchase Prediction |
| Demo | CartSense — Random Forest with Gradio |

**Conclusion:** Random Forest offers the strongest observed precision–recall balance on the shared test split, achieving the highest Test F1-score (0.6829), the team's primary metric for final model selection. CartSense demonstrates how a trained model and its fitted preprocessing can be reused for customer-session predictions without retraining, while the documented limitations define the next steps for a more rigorous, real-world deployment.
