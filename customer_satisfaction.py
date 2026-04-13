"""
Customer Satisfaction Driver Analysis with Random Forest
=========================================================
Trains a Random Forest classifier to predict customer satisfaction,
then uses GridSearchCV hyperparameter tuning and feature importance
analysis to identify the top product and service drivers.

Dataset: customer satisfaction.csv
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


RANDOM_STATE = 1502
TARGET_COL   = "satisfaction_Satisfied"
DROP_COLS    = ["id", TARGET_COL]
DEMO_COLS    = ["age", "gender_Male", "lifecycle_Returning"]


# ── Data Loading ──────────────────────────────────────────────────────────────

def load_data(filepath: str) -> pd.DataFrame:
    """Load data and one-hot encode categorical variables."""
    df = pd.read_csv(filepath)
    df = pd.get_dummies(df, drop_first=True)
    print(f"Shape after encoding: {df.shape}")
    return df


# ── EDA ───────────────────────────────────────────────────────────────────────

def print_group_averages(df: pd.DataFrame):
    """Compare mean feature values for satisfied vs not satisfied customers."""
    print("\nAverage values by satisfaction group:")
    print(df.groupby(TARGET_COL).mean().T.to_string())


def plot_correlation_heatmap(X: pd.DataFrame):
    """Heatmap of feature correlations to detect multicollinearity."""
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        data=X.corr(),
        ax=ax,
        annot=True,
        fmt=".1f",
        center=0,
        cmap="coolwarm",
        linewidths=0.5,
        linecolor="white",
    )
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("correlation_heatmap.png", dpi=150)
    plt.show()
    print("Saved: correlation_heatmap.png")


# ── Modelling ─────────────────────────────────────────────────────────────────

def train_baseline(X_train, y_train) -> RandomForestClassifier:
    """Fit a baseline Random Forest with 100 estimators."""
    model = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def tune_model(X: pd.DataFrame, y: pd.Series) -> RandomForestClassifier:
    """
    Grid search over n_estimators, max_depth, min_samples_split,
    min_samples_leaf, and max_features using 3-fold CV.
    """
    param_grid = {
        "n_estimators":     [100, 200],
        "max_depth":        [None, 5],
        "min_samples_split": [2, 5],
        "min_samples_leaf":  [1, 2],
        "max_features":     ["sqrt", "log2"],
    }
    base_model = RandomForestClassifier(random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        base_model, param_grid=param_grid, cv=3, n_jobs=-1, verbose=1
    )
    grid_search.fit(X, y)

    print(f"Best parameters : {grid_search.best_params_}")
    print(f"Best CV score   : {grid_search.best_score_:.4f}")

    tuned = RandomForestClassifier(**grid_search.best_params_, random_state=RANDOM_STATE)
    tuned.fit(X, y)
    return tuned


# ── Feature Importance ────────────────────────────────────────────────────────

def analyse_feature_importance(model, X: pd.DataFrame,
                                exclude_cols: list = None) -> pd.Series:
    """
    Extract and return feature importances, excluding demographic columns.
    """
    importance = pd.Series(
        model.feature_importances_,
        index=X.columns,
        name="importance",
    )
    if exclude_cols:
        importance = importance.drop(
            [c for c in exclude_cols if c in importance.index]
        )
    return importance.sort_values(ascending=False)


def plot_top_drivers(importance: pd.Series, n: int = 5):
    """Horizontal bar chart of the top N feature importance scores."""
    importance.head(n).plot(kind="barh", figsize=(8, 4))
    plt.title(f"Top {n} Satisfaction Drivers")
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    plt.savefig("top_drivers.png", dpi=150)
    plt.show()
    print("Saved: top_drivers.png")


def plot_driver_quadrant(importance: pd.Series, X: pd.DataFrame,
                          exclude_cols: list = None):
    """
    Scatter plot of importance (y-axis) vs average score (x-axis)
    to classify drivers for stakeholder communication.
    """
    cols_to_keep = [c for c in X.columns if c not in (exclude_cols or [])]
    scoring = X[cols_to_keep].mean().rename("scoring")
    df_drivers = pd.concat([importance, scoring], axis=1).dropna()

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(df_drivers["scoring"], df_drivers["importance"], color="black", s=50)

    for idx, row in df_drivers.iterrows():
        ax.annotate(idx, (row["scoring"], row["importance"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)

    mean_score = df_drivers["scoring"].mean()
    mean_imp   = df_drivers["importance"].mean()
    ax.axvline(mean_score, linestyle="--", color="grey", linewidth=0.8)
    ax.axhline(mean_imp,   linestyle="--", color="grey", linewidth=0.8)

    ax.set_xlabel("Average Score")
    ax.set_ylabel("Feature Importance")
    ax.set_title("Driver Quadrant Analysis")
    plt.tight_layout()
    plt.savefig("driver_quadrant.png", dpi=150)
    plt.show()
    print("Saved: driver_quadrant.png")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    DATA_PATH = "customer satisfaction.csv"

    df = load_data(DATA_PATH)

    y = df[TARGET_COL]
    X = df.drop(columns=DROP_COLS)

    print_group_averages(df)
    plot_correlation_heatmap(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    baseline = train_baseline(X_train, y_train)
    baseline_acc = accuracy_score(y_test, baseline.predict(X_test))
    print(f"\nBaseline accuracy: {baseline_acc:.4f}")

    tuned = tune_model(X, y)

    importance = analyse_feature_importance(tuned, X, exclude_cols=DEMO_COLS)

    plot_top_drivers(importance, n=5)
    plot_driver_quadrant(importance, X, exclude_cols=DEMO_COLS)
