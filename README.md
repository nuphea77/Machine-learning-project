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

Class imbalance is considered during model development, with the final group-wide approach subject to instructor confirmation.

## 4. Machine Learning Models

Each member is responsible for implementing an individual machine learning model.

| Member | Algorithm | Status |
|---|---|---|
| Thong Nuphea | Support Vector Machine (SVM) | Completed |
| Member 2 | To be added | In progress |
| Member 3 | To be added | In progress |
| Member 4 | To be added | In progress |
| HEANG Sokhadanin | Decision Tree |In progress|

### 4.1 Support Vector Machine (SVM)

The SVM model was trained using three different kernels:

- Linear
- Radial Basis Function (RBF)
- Polynomial

Hyperparameter tuning was performed using **GridSearchCV with 5-fold Stratified Cross-Validation**.

A total of 36 hyperparameter combinations were evaluated through 180 cross-validation fits.

The SVM experiment uses `class_weight="balanced"` to account for class imbalance without applying oversampling or undersampling.

**Best Model: Polynomial SVM**

Best hyperparameters:

| Hyperparameter | Value |
|---|---|
| Kernel | Polynomial |
| C | 1 |
| Gamma | scale |
| Degree | 2 |
| Coef0 | 1 |
| Class Weight | balanced |

**SVM Performance**

| Metric | Score |
|---|---:|
| Cross-Validation F1 | 0.6594 |
| Test Accuracy | 87.83% |
| Test Precision | 58.45% |
| Test Recall | 76.96% |
| Test F1 Score | 0.6644 |

## 4.2 Decision Tree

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
| Test Accuracy | 87.51 |
| Test Precision | 57.09 |
| Test Recall | 81.15 |
| Test F1 Score | 0.6703 |
| Test ROC-AUC | 0.8784 |
| Training Time | 0.03 seconds |
### 4.3 Other Machine Learning Models

Other group members will add descriptions of their algorithms, preprocessing requirements, hyperparameter tuning methods, and evaluation results after completing their individual experiments.

## 5. Model Performance Comparison

All models are evaluated using the same held-out test dataset.

The main evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Baseline | 0.8435 | 0.0000 | 0.0000 | 0.0000 |
| Polynomial SVM | 0.8783 | 0.5845 | 0.7696 | 0.6644 |
| Model 2 | Pending | Pending | Pending | Pending |
| Model 3 | Pending | Pending | Pending | Pending |
| Model 4 | Pending | Pending | Pending | Pending |
| Decision Tree | 0.8751 | 0.5709 | 0.8115 | 0.6703 |

Additional results will be updated as each member completes their model.

## 6. Project Structure

```text
Machine-learning-project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb
│   ├── 02_nuphea_svm.ipynb
│   └── 06_Sokhadanin_HEANG_decision_tree.ipynb
│
├── models/
│   ├── best_svm_model.joblib
│   └── SokhadaninHEANG_decision_tree.joblib
│
├── results/
│
├── slides/
│
├── requirements.txt
│
└── README.md
```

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

### Individual Models

Open the notebook corresponding to the machine learning algorithm.

For SVM:

`notebooks/02_nuphea_svm.ipynb`

The SVM notebook loads the required data directly from GitHub.

Run the notebook cells in order to reproduce the preprocessing, hyperparameter tuning, training, and evaluation.

**Note:** Full SVM GridSearchCV training involves 180 cross-validation fits and may require significant computation time.

Saved model files are available in the `models/` folder.

## 9. Team Members and Contributions

| Member | Responsibilities |
|---|---|
| Thong Nuphea | Group Leader, SVM Implementation, Hyperparameter Tuning, Model Evaluation |
| Member 2 | To be added |
| Member 3 | To be added |
| Sray Lihor | Gradient Boosting Implementation, Data Cleaning, Feature Engineering, Preprocessing |
| Heang Sokhadanin | Decision Tree Implementation, Train and Test split, preprocessing |

Each member is responsible for developing, testing, and documenting their assigned machine learning model.

## 10. Course Information

**Course:** Fundamentals of Machine Learning

**Institution:** Cambodia Academy of Digital Technology (CADT)

**Instructor:** Mr. HIM Soklong

**Project Type:** Group Machine Learning Project

**Group Size:** 5 Members
