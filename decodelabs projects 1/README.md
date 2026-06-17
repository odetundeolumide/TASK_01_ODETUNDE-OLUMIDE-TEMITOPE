# Titanic Survival Analysis & Prediction

**DecodeLabs Internship Project 1 — Week One**
Data Cleaning · Exploratory Data Analysis · Visualization · Classification Modeling

---

## Author

**Odetunde Olumide Temitope**
LinkedIn: [www.linkedin.com/in/olumide-temitope-odetunde-209924201](https://www.linkedin.com/in/olumide-temitope-odetunde-209924201)

---

## Project Overview

This is a full, self-contained walk-through of the classic Titanic passenger survival problem, used here as a DecodeLabs Week 1 internship project to demonstrate the complete data science workflow end to end: understanding a raw dataset, cleaning it, exploring it for patterns, visualizing the findings, and finally building and comparing several classification models to predict survival. Rather than jumping straight to modeling, the notebook is organized into five explicit tasks that mirror how a real analysis is structured — collect and understand, clean, explore, visualize, and model.

## Dataset

- **File:** `Titanic_Titanic.xlsx`, loaded locally
- **Shape:** 891 rows × 12 columns
- **Schema:** matches the well-known Titanic passenger dataset (commonly sourced from the [Kaggle "Titanic — Machine Learning from Disaster" competition](https://www.kaggle.com/competitions/titanic)) — `PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`
- **Target:** `Survived` (0 = did not survive, 1 = survived)

| Column | Type | Description |
|---|---|---|
| PassengerId | int | Unique passenger identifier |
| Survived | int | Target: 0 = Did not survive, 1 = Survived |
| Pclass | int | Ticket class: 1 = First, 2 = Second, 3 = Third |
| Name | str | Full name of passenger |
| Sex | str | Gender of passenger |
| Age | float | Age in years |
| SibSp | int | Number of siblings/spouses aboard |
| Parch | int | Number of parents/children aboard |
| Ticket | str | Ticket number |
| Fare | float | Passenger fare paid |
| Cabin | str | Cabin number (mostly missing) |
| Embarked | str | Port of embarkation: C = Cherbourg, Q = Queenstown, S = Southampton |

The dataset represents real passenger records from the RMS Titanic (1912), used here to predict survival from features like class, age, gender, and family situation.

## Tools & Libraries

| Category | Libraries |
|---|---|
| Data handling | pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Preprocessing | scikit-learn (`StandardScaler`) |
| Modeling | scikit-learn (`DecisionTreeClassifier`, `LogisticRegression`, `RandomForestClassifier`), XGBoost (`XGBClassifier`) |
| Evaluation | scikit-learn (`classification_report`, `confusion_matrix`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `learning_curve`) |

## Project Workflow — Task by Task

### Task 1: Data Collection & Dataset Understanding
The goal here is purely orientation: load the dataset and understand what's in it before touching anything. `Titanic_Titanic.xlsx` is read into a DataFrame, confirmed to be **891 rows × 12 columns**, and inspected with `head()`, `info()`, and `describe(include='all')` to see column types, value ranges, and what a typical row looks like. A column reference table (above) documents what each field represents, closing with a one-line summary of what the dataset is: real RMS Titanic passenger records used to predict survival.

### Task 2: Data Cleaning & Preprocessing
The goal is to handle missing values, remove duplicates, and get every column into a model-ready format. A missing-value audit finds three problem columns: **Age** (177 missing, 19.87%), **Cabin** (687 missing, 77.10%), and **Embarked** (2 missing, 0.22%). A duplicate check finds zero duplicate rows. From there, six concrete cleaning steps are applied in sequence:

1. **Age** missing values are filled with the median (chosen over the mean for robustness to outliers)
2. **Embarked** missing values are filled with the mode (the most common port)
3. **Cabin** is dropped entirely — at 77% missing, there isn't enough signal left to impute reliably
4. **PassengerId**, **Name**, and **Ticket** are dropped as identifier-like columns with no predictive value
5. **Sex** and **Embarked** are label-encoded into integers (`male=0/female=1`; `S=0/C=1/Q=2`) so they can be used by numeric models
6. A new feature, **FamilySize**, is engineered as `SibSp + Parch + 1` (the passenger plus their siblings/spouses and parents/children)

After these steps the dataset has **891 rows × 9 columns** with **zero missing values remaining**, and the dtypes are confirmed to all be numeric.

### Task 3: Exploratory Data Analysis (EDA)
The goal is to calculate basic statistics, identify trends, and summarize what the data is saying before modeling. Value counts and group-bys are used to break survival down by gender and class, then turned into explicit survival rates:

- **Overall survival rate:** 38.4% survived, 61.6% did not (549 vs. 342 passengers)
- **Survival by gender:** 74.2% of female passengers survived (314 total) vs. just 18.9% of male passengers (577 total)
- **Survival by class:** 63.0% in 1st class survived (216 total), 47.3% in 2nd class (184 total), and only 24.2% in 3rd class (491 total)

An IQR-based outlier check is also run on `Age`, `Fare`, and `FamilySize`, flagging 66, 116, and 91 outliers respectively — useful context for later modeling, since tree-based models are largely insensitive to these while distance- or coefficient-based models can be more sensitive to extreme values.

### Task 4: Data Visualization
The goal is to communicate the EDA findings as charts rather than just numbers. A single six-panel figure (`titanic_insights.png`) brings everything together: an overall survival count bar chart, survival rate by gender, survival rate by class, an overlaid age-distribution histogram split by survival outcome, a fare boxplot split by survival outcome, and a feature correlation heatmap across all cleaned columns. This is followed by a written summary of findings:

| Insight | Finding |
|---|---|
| Overall Survival Rate | Only 38.4% of passengers survived |
| Gender Impact | Females had ~74% survival rate vs. males ~19% |
| Class Impact | 1st class: 63% survival; 3rd class: only 24% |
| Age | Children had higher survival; elderly had lower rates |
| Fare | Higher-fare passengers (mostly 1st class) survived more |
| Family Size | Small families (2–4) had better survival odds than solo travelers or large groups |

The notebook's own conclusion from this stage: survival was heavily shaped by gender ("women first"), class (wealth correlating with priority access to lifeboats), and age (children prioritized) — directly reflecting the historical "women and children first" evacuation protocol.

### Task 5: Predictive Model
The goal is to build a model (or several) and compare them on standard evaluation metrics rather than relying on a single number.

**Setup.** The target `Survived` is separated from the features, the feature matrix is standardized with `StandardScaler`, and the data is split into a 70/30 train/test set (`X_train`: 623 rows, `X_test`: 268 rows).

**Four models are trained and evaluated on the same test set:**

- **Decision Tree** — a single tree fit with default parameters, plus a learning curve (train vs. validation accuracy across increasing training-set sizes) to visually check for over/underfitting
- **XGBoost** — a gradient-boosted ensemble, evaluated with both classification metrics and train/test RMSE to gauge the generalization gap directly
- **Logistic Regression** — a linear baseline classifier (`max_iter=1000`)
- **Random Forest** — a bagged ensemble of decision trees (`random_state=42`)

Each model's predictions are scored with a full classification report, and all four are then brought together into comparison tables and a grouped bar chart, plus a 2×2 grid of confusion matrices for direct visual comparison.

## Results

**Accuracy by model:**

| Model | Accuracy |
|---|---|
| Decision Tree | 0.7649 |
| XGBoost | 0.7724 |
| Random Forest | 0.7910 |
| Logistic Regression | **0.8060** |

**Precision / Recall / F1 by model (positive class = Survived):**

| Model | Precision | Recall | F1-Score |
|---|---|---|---|
| Decision Tree | 0.726 | 0.694 | 0.710 |
| XGBoost | 0.740 | 0.694 | 0.716 |
| Random Forest | 0.762 | 0.721 | 0.741 |
| Logistic Regression | **0.792** | **0.721** | **0.755** |

**Best model by F1-Score: Logistic Regression.**

XGBoost's run also reports a training RMSE of 0.165 against a testing RMSE of 0.477 — a generalization gap of about 0.31, indicating some overfitting relative to its test-time performance, even though its accuracy lands close to Random Forest's.

## Interpreting the Results

Logistic Regression — the simplest model in the lineup — comes out on top on every metric reported: accuracy, precision, recall, and F1. That's a useful and common result on a dataset like this one: with only 9 features and fairly clean, mostly linear relationships (being female, being in 1st class, and being young are all strongly and fairly independently associated with survival), a well-regularized linear model can match or beat more complex tree ensembles, which have more capacity to overfit on a dataset of this size (623 training rows). The Decision Tree's lower, more bunched-up scores are consistent with a single unpruned tree, which tends to overfit training data and generalize less well than an ensemble.

One implementation detail worth flagging for anyone extending this notebook: `StandardScaler` is fit on the full feature set *before* the train/test split (`x_scaled = scaler.fit_transform(x)`, then split afterward). This means the scaler's mean and standard deviation are computed using information from what later becomes the test set — a mild form of data leakage. In practice, because scaling only shifts and rescales features rather than using the target, the effect on these results is likely small, but the methodologically tighter approach (as used in this author's Fraud Detection project) is to fit the scaler on the training split only, then apply that same transform to the test split.

## Repository Structure

```
titanic-survival-project/
├── DecodelabsProject_1.ipynb     # Main notebook (this project)
├── Titanic_Titanic.xlsx          # Dataset (source separately, see below)
├── titanic_insights.png          # Saved figure: 6-panel EDA visualization
├── compare.png                   # Saved figure: model accuracy comparison
├── confusion_matrix.png          # Saved figure: 2x2 confusion matrices
└── README.md
```

## How to Run

1. Obtain a Titanic passenger dataset matching the schema above (e.g. the [Kaggle Titanic competition data](https://www.kaggle.com/competitions/titanic)) and save it as `Titanic_Titanic.xlsx` in the same folder as the notebook.
2. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn xgboost scipy
   ```
3. Open `DecodelabsProject_1.ipynb` in Jupyter and run all cells top to bottom.

## Possible Extensions

- Fit `StandardScaler` on the training split only, then transform the test split with that same fitted scaler, to remove the minor leakage noted above
- Add cross-validated hyperparameter tuning (`GridSearchCV`/`RandomizedSearchCV`) for each model instead of comparing default parameters
- Engineer a title feature from the `Name` column (Mr./Mrs./Miss/Master, etc.), which is a well-known strong predictor on this dataset
- Try stratified k-fold cross-validation instead of a single train/test split, for a more stable estimate of each model's performance

## Connect

If you'd like to discuss this project or other data science work, feel free to connect on LinkedIn: [www.linkedin.com/in/olumide-temitope-odetunde-209924201](https://www.linkedin.com/in/olumide-temitope-odetunde-209924201)
