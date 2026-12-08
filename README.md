# Heart Disease Classification (End-to-End Machine Learning)

An end-to-end supervised machine learning project that predicts whether a patient has heart disease based on clinical medical attributes using Python and Scikit-Learn.

---

## Table of Contents

- [Problem Definition](#problem-definition)
- [Dataset & Features](#dataset--features)
- [Project Structure](#project-structure)
- [Workflow](#workflow)
- [Results & Model Evaluation](#results--model-evaluation)
- [Getting Started](#getting-started)
- [Future Improvements](#future-improvements)

---

## Problem Definition

> Given clinical parameters about a patient, can we predict whether or not they have heart disease?

- **Task type:** Binary Classification (`1` = Heart Disease, `0` = No Heart Disease)
- **Target benchmark:** 95% accuracy during proof-of-concept exploration.

---

## Dataset & Features

The dataset (`heart-disease.csv`) is based on the Cleveland Heart Disease dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/heart+Disease) (also hosted on [Kaggle](https://www.kaggle.com/datasets/sumaiyatasmeem/heart-disease-classification-dataset)).

- **Rows:** 303 patients
- **Columns:** 14 (13 clinical features + 1 target label)
- **Missing values:** 0
- **Class balance:** `165` positive (`target = 1`), `138` negative (`target = 0`)

### Feature Dictionary

| Feature | Description | Values / Notes |
| --- | --- | --- |
| `age` | Age in years | Numeric (29–77) |
| `sex` | Biological sex | `1` = Male (207), `0` = Female (96) |
| `cp` | Chest pain type | `0`: Typical angina, `1`: Atypical angina, `2`: Non-anginal pain, `3`: Asymptomatic |
| `trestbps` | Resting blood pressure (mm Hg on admission) | Numeric (>130–140 typically cause for concern) |
| `chol` | Serum cholesterol in mg/dl | Numeric (>200 typically cause for concern) |
| `fbs` | Fasting blood sugar > 120 mg/dl | `1` = True, `0` = False |
| `restecg` | Resting electrocardiographic results | `0`: Normal, `1`: ST-T wave abnormality, `2`: Probable/definite left ventricular hypertrophy |
| `thalach` | Maximum heart rate achieved | Numeric |
| `exang` | Exercise-induced angina | `1` = Yes, `0` = No |
| `oldpeak` | ST depression induced by exercise relative to rest | Numeric |
| `slope` | Slope of the peak exercise ST segment | `0`: Upsloping, `1`: Flatsloping, `2`: Downsloping |
| `ca` | Number of major vessels colored by fluoroscopy | `0`–`3` |
| `thal` | Thallium stress test result | `1, 3`: Normal, `6`: Fixed defect, `7`: Reversible defect |
| `target` | Heart disease diagnosis (predicted attribute) | `1` = Yes, `0` = No |

---

## Project Structure

```text
Heart_Disease_project/
├── end-to-end-heart-desease-classification.ipynb   # Main analysis, EDA, modeling & evaluation notebook
├── heart-disease.csv                               # Cleveland heart disease dataset (303 x 14)
└── README.md                                       # Project documentation
```

---

## Workflow

1. **Exploratory Data Analysis (EDA)**
   - Inspected class distribution, data types, summary statistics, and missing values.
   - Analyzed target relationships across `sex`, `age` vs. `thalach`, and chest pain type (`cp`).
   - Visualized pairwise correlations across all 14 variables using a Seaborn correlation heatmap.
2. **Data Splitting**
   - 80/20 train-test split (`train_test_split` with `np.random.seed(42)` → 242 training samples, 61 test samples).
3. **Baseline Model Comparison**
   - Evaluated `LogisticRegression`, `KNeighborsClassifier`, and `RandomForestClassifier`.
4. **Hyperparameter Tuning**
   - **KNN (Manual tuning):** Tested `n_neighbors` from `1` to `20`.
   - **Logistic Regression & Random Forest (`RandomizedSearchCV`):** 5-fold CV with 20 random parameter combinations.
   - **Logistic Regression (`GridSearchCV`):** 5-fold CV across 30 logarithmically spaced `C` values (`solver="liblinear"`).
5. **Model Evaluation & Feature Importance**
   - Assessed the tuned Logistic Regression model using ROC curve, confusion matrix, classification report, 5-fold cross-validated metrics, and learned feature coefficients (`coef_`).

---

## Results & Model Evaluation

### Model Accuracy Comparison (Test Set, n = 61)

| Model | Baseline Accuracy | Tuned Accuracy | Notes |
| --- | --- | --- | --- |
| **Logistic Regression** | **88.52%** | **88.52%** | Best `GridSearchCV` params: `C ≈ 0.2043`, `solver='liblinear'` |
| **Random Forest** | 83.61% | 86.89% | Tuned via `RandomizedSearchCV` (`n_estimators=210`, `max_depth=3`, `min_samples_split=4`, `min_samples_leaf=19`) |
| **K-Nearest Neighbors** | 68.85% | 75.41% | Best at `n_neighbors=11` |

### Tuned Logistic Regression Performance

**Test Set Confusion Matrix (`[[25, 4], [3, 29]]`):**
- True Negatives: `25` | False Positives: `4`
- False Negatives: `3` | True Positives: `29`

**Test Set Classification Report:**
- **Class `0` (No Disease):** Precision `0.89`, Recall `0.86`, F1-Score `0.88`
- **Class `1` (Disease):** Precision `0.88`, Recall `0.91`, F1-Score `0.89`

**5-Fold Cross-Validation Metrics (`LogisticRegression(C=0.1852, solver="liblinear")`):**

| Metric | 5-Fold CV Mean |
| --- | --- |
| Accuracy | **84.47%** |
| Precision | **82.08%** |
| Recall | **92.12%** |
| F1-Score | **86.73%** |

### Top Influential Features (Logistic Regression Coefficients)

- **Positive association with heart disease:** `cp` (`+0.650`), `slope` (`+0.435`), `restecg` (`+0.298`)
- **Negative association with heart disease:** `sex` (`-0.826`), `thal` (`-0.663`), `ca` (`-0.625`), `exang` (`-0.583`), `oldpeak` (`-0.564`)

---

## Getting Started

### Prerequisites

- Python 3.8+
- `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`

### Installation & Usage

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/Heart_Disease_project.git
   cd Heart_Disease_project
   ```

2. Install the required packages:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn jupyter
   ```

3. Launch Jupyter Notebook and open `end-to-end-heart-desease-classification.ipynb`:
   ```bash
   jupyter notebook end-to-end-heart-desease-classification.ipynb
   ```

---

## Future Improvements

- Apply feature scaling (e.g., `StandardScaler`) in a Scikit-Learn `Pipeline` to improve convergence and KNN performance.
- Experiment with gradient boosting classifiers (XGBoost, LightGBM, CatBoost) to evaluate whether performance can approach the 95% proof-of-concept goal.
- Consider adding a `.gitignore` (to exclude `.ipynb_checkpoints/`) and a `requirements.txt` before pushing to GitHub.
