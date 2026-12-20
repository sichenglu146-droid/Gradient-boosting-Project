"""Compare two classifiers using the labelled Home Credit application table."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay, RocCurveDisplay, average_precision_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
OUTPUT = Path(__file__).parent / "outputs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive, archive.open("application_train.csv") as source:
        data = pd.read_csv(source)
    target = data.pop("TARGET")
    features = data.drop(columns="SK_ID_CURR")
    # A positive 365243 is outside the meaning of the elapsed-days field.
    features["DAYS_EMPLOYED"] = features["DAYS_EMPLOYED"].replace(365243, float("nan"))
    categorical = list(features.select_dtypes(include=["object", "string"]).columns)
    numeric = list(features.columns.difference(categorical))
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, stratify=target, random_state=SEED
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    # Encoding inside each pipeline keeps category discovery within each fold.
    prepare_logistic = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")
        ), categorical),
    ])
    prepare_boosting = ColumnTransformer([
        ("numeric", "passthrough", numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    models = {
        "Logistic regression": (
            make_pipeline(prepare_logistic, LogisticRegression(max_iter=1000)),
            {"logisticregression__C": [0.1, 1.0]},
        ),
        "LightGBM": (
            make_pipeline(prepare_boosting, LGBMClassifier(
                n_estimators=300, learning_rate=0.05, n_jobs=4,
                random_state=SEED, verbosity=-1, importance_type="gain",
            )),
            {"lgbmclassifier__num_leaves": [15, 31]},
        ),
    }
    OUTPUT.mkdir(exist_ok=True)
    results = []
    review = []
    budget = len(y_test) // 10
    positive_total = int(y_test.sum())
    fig, (roc_axis, pr_axis) = plt.subplots(1, 2, figsize=(11, 4))
    for name, (pipeline, grid) in models.items():
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=folds, error_score="raise")
        search.fit(x_train, y_train)
        probability = search.predict_proba(x_test)[:, 1]
        # Stable sorting breaks score ties by the fixed holdout row order.
        highest_risk = pd.Series(probability).sort_values(
            ascending=False, kind="stable"
        ).index[:budget]
        found = int(y_test.iloc[highest_risk].sum())
        review.append({
            "model": name,
            "reviewed": budget,
            "positive_cases_found": found,
            "precision_at_10pct": found / budget,
            "recall_at_10pct": found / positive_total,
        })
        results.append({
            "model": name,
            "selected_parameters": search.best_params_,
            "cv_roc_auc_mean": search.best_score_,
            "cv_roc_auc_sd": float(search.cv_results_["std_test_score"][search.best_index_]),
            "test_roc_auc": roc_auc_score(y_test, probability),
            "test_average_precision": average_precision_score(y_test, probability),
        })
        RocCurveDisplay.from_predictions(y_test, probability, name=name, ax=roc_axis)
        PrecisionRecallDisplay.from_predictions(y_test, probability, name=name, ax=pr_axis)
        if name == "LightGBM":
            estimator = search.best_estimator_
            pd.Series(
                estimator.named_steps["lgbmclassifier"].feature_importances_,
                index=estimator.named_steps["columntransformer"].get_feature_names_out(),
                name="split_gain",
            ).sort_values(ascending=False).to_csv(OUTPUT / "feature_importance.csv")
    pd.DataFrame(review).to_csv(OUTPUT / "review_top_10pct.csv", index=False)
    roc_axis.plot([0, 1], [0, 1], "--", color="gray")
    pr_axis.axhline(y_test.mean(), linestyle="--", color="gray")
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_curves.png", dpi=160)
    (OUTPUT / "model_comparison.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
