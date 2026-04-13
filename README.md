# Customer Satisfaction Driver Analysis with Random Forest

Builds a Random Forest classifier to predict customer satisfaction, then applies GridSearchCV hyperparameter tuning and feature importance analysis to surface the product and service attributes that most influence satisfaction scores.

## Business Context

Understanding what drives customer satisfaction allows a company to prioritise improvements with the highest expected impact. This project identifies those drivers and segments them into a quadrant plot (high importance / high score, high importance / low score, etc.) to guide strategic decision-making.

## Dataset

`customer satisfaction.csv` contains customer survey data including demographic information (age, gender, lifecycle stage) and satisfaction ratings for multiple product and service attributes, along with a binary `satisfaction` label.

## Methodology

**Preprocessing:** Categorical variables (gender, lifecycle, satisfaction) are one-hot encoded with `drop_first=True` to avoid multicollinearity.

**EDA:** Group mean comparison between satisfied and non-satisfied customers, and a Pearson correlation heatmap across features.

**Train/Test Split:** 80/20 stratified split with `random_state=1502`.

**Baseline Model:** Random Forest with 100 estimators.

**Hyperparameter Tuning:** GridSearchCV with 3-fold cross-validation across n_estimators, max_depth, min_samples_split, min_samples_leaf, and max_features.

**Feature Importance:** Extracted from the tuned model. Demographic columns (age, gender, lifecycle) are excluded so the analysis focuses on actionable product and service drivers.

**Driver Quadrant Plot:** A scatter plot of importance vs average score with mean-line dividers, used for stakeholder presentation.

## Project Structure

```
07_customer_satisfaction_rf/
├── customer_satisfaction.py  # Full analysis pipeline
├── requirements.txt
└── README.md
```

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

Place `customer satisfaction.csv` in the same directory and run:

```bash
python customer_satisfaction.py
```

Outputs: `correlation_heatmap.png`, `top_drivers.png`, `driver_quadrant.png`.
