"""Small, reusable scikit-learn framework for tabular supervised learning.

Supports classification and regression with leakage-safe preprocessing,
cross-validation model comparison, optional hyperparameter search, evaluation,
and persistence. Install dependencies with: pip install pandas scikit-learn joblib
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, KFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


Task = Literal["classification", "regression"]


class MLFramework:
    """End-to-end tabular ML helper. Pass a pandas DataFrame and target name."""

    def __init__(self, task: Task = "classification", test_size: float = 0.2,
                 random_state: int = 42, cv: int = 5):
        if task not in ("classification", "regression"):
            raise ValueError("task must be 'classification' or 'regression'")
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
        self.task, self.test_size = task, test_size
        self.random_state, self.cv = random_state, cv
        self.target: str | None = None
        self.feature_names: list[str] = []
        self.models: dict[str, Pipeline] = {}
        self.results: pd.DataFrame | None = None
        self.best_name: str | None = None
        self.best_model: Pipeline | None = None

    def _make_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        numeric = X.select_dtypes(include=np.number).columns.tolist()
        categorical = [c for c in X.columns if c not in numeric]
        num_pipe = Pipeline([("impute", SimpleImputer(strategy="median")),
                             ("scale", StandardScaler())])
        cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                             ("encode", OneHotEncoder(handle_unknown="ignore"))])
        return ColumnTransformer([("numeric", num_pipe, numeric),
                                  ("categorical", cat_pipe, categorical)],
                                 remainder="drop", sparse_threshold=0)

    def _estimators(self) -> dict[str, Any]:
        if self.task == "classification":
            return {
                "logistic_regression": LogisticRegression(max_iter=2000,
                    class_weight="balanced", random_state=self.random_state),
                "random_forest": RandomForestClassifier(n_estimators=300,
                    class_weight="balanced", random_state=self.random_state,
                    n_jobs=-1),
                "extra_trees": ExtraTreesClassifier(n_estimators=300,
                    class_weight="balanced", random_state=self.random_state,
                    n_jobs=-1),
                "hist_gradient_boosting": HistGradientBoostingClassifier(
                    random_state=self.random_state),
            }
        return {
            "ridge": Ridge(),
            "random_forest": RandomForestRegressor(n_estimators=300,
                random_state=self.random_state, n_jobs=-1),
            "extra_trees": ExtraTreesRegressor(n_estimators=300,
                random_state=self.random_state, n_jobs=-1),
            "hist_gradient_boosting": HistGradientBoostingRegressor(
                random_state=self.random_state),
        }

    def fit(self, data: pd.DataFrame, target: str,
            models: list[str] | None = None) -> pd.DataFrame:
        """Split data, compare models by cross-validation, and fit the winner."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame")
        if target not in data:
            raise ValueError(f"Target column {target!r} is missing")
        clean = data.dropna(subset=[target]).copy()
        if clean.empty or clean.shape[1] < 2:
            raise ValueError("Data must contain a target and at least one feature")
        self.target = target
        X, y = clean.drop(columns=target), clean[target]
        self.feature_names = X.columns.tolist()
        stratify = y if self.task == "classification" and y.value_counts().min() >= 2 else None
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=self.test_size, random_state=self.random_state,
            stratify=stratify)

        candidates = self._estimators()
        if models:
            unknown = set(models) - candidates.keys()
            if unknown:
                raise ValueError(f"Unknown models: {sorted(unknown)}; choose from {list(candidates)}")
            candidates = {k: candidates[k] for k in models}
        if not candidates:
            raise ValueError("Select at least one model")
        folds = min(self.cv, int(self.y_train.value_counts().min())) if stratify is not None else self.cv
        if folds < 2:
            folds = 2
        splitter = (StratifiedKFold(n_splits=folds, shuffle=True,
                                    random_state=self.random_state)
                    if self.task == "classification" else
                    KFold(n_splits=self.cv, shuffle=True,
                          random_state=self.random_state))
        scoring = ("f1_weighted" if self.task == "classification" else "neg_root_mean_squared_error")
        rows = []
        self.models = {}
        for name, estimator in candidates.items():
            pipe = Pipeline([("preprocess", self._make_preprocessor(X)),
                             ("model", estimator)])
            scores = cross_validate(pipe, self.X_train, self.y_train,
                                    cv=splitter, scoring=scoring,
                                    n_jobs=None, error_score="raise")
            pipe.fit(self.X_train, self.y_train)
            self.models[name] = pipe
            rows.append({"model": name, "cv_score": scores["test_score"].mean(),
                         "cv_std": scores["test_score"].std()})
        self.results = pd.DataFrame(rows).sort_values("cv_score", ascending=False).reset_index(drop=True)
        self.best_name = str(self.results.iloc[0]["model"])
        self.best_model = self.models[self.best_name]
        return self.results

    def evaluate(self, model_name: str | None = None) -> dict[str, Any]:
        """Evaluate a fitted candidate on the held-out test set."""
        name = model_name or self.best_name
        if name is None or name not in self.models:
            raise ValueError("Call fit() first, or select a fitted model name")
        model = self.models[name]
        pred = model.predict(self.X_test)
        if self.task == "regression":
            return {"model": name, "rmse": mean_squared_error(self.y_test, pred) ** 0.5,
                    "mae": mean_absolute_error(self.y_test, pred),
                    "r2": r2_score(self.y_test, pred)}
        out: dict[str, Any] = {
            "model": name, "accuracy": accuracy_score(self.y_test, pred),
            "precision_weighted": precision_score(self.y_test, pred, average="weighted", zero_division=0),
            "recall_weighted": recall_score(self.y_test, pred, average="weighted", zero_division=0),
            "f1_weighted": f1_score(self.y_test, pred, average="weighted", zero_division=0),
            "confusion_matrix": confusion_matrix(self.y_test, pred).tolist(),
            "classification_report": classification_report(self.y_test, pred, zero_division=0),
        }
        if hasattr(model, "predict_proba") and self.y_test.nunique() == 2:
            probs = model.predict_proba(self.X_test)[:, 1]
            out["roc_auc"] = roc_auc_score(self.y_test, probs)
        return out

    def tune(self, model_name: str, param_grid: dict[str, list[Any]],
             scoring: str | None = None) -> Pipeline:
        """Tune a candidate with GridSearchCV using only the training split."""
        if model_name not in self.models:
            raise ValueError("Call fit() first and provide a fitted model name")
        scorer = scoring or ("f1_weighted" if self.task == "classification" else "neg_root_mean_squared_error")
        search = GridSearchCV(self.models[model_name],
                              {f"model__{k}": v for k, v in param_grid.items()},
                              cv=self.cv, scoring=scorer, n_jobs=-1)
        search.fit(self.X_train, self.y_train)
        self.models[model_name] = search.best_estimator_
        if model_name == self.best_name:
            self.best_model = search.best_estimator_
        return search.best_estimator_

    def predict(self, data: pd.DataFrame, probabilities: bool = False):
        if self.best_model is None:
            raise ValueError("Call fit() first")
        aligned = data.reindex(columns=self.feature_names)
        if probabilities:
            if not hasattr(self.best_model, "predict_proba"):
                raise ValueError("The selected model does not provide probabilities")
            return self.best_model.predict_proba(aligned)
        return self.best_model.predict(aligned)

    def save(self, path: str | Path) -> None:
        if self.best_model is None:
            raise ValueError("Call fit() before saving")
        joblib.dump({"task": self.task, "target": self.target,
                     "feature_names": self.feature_names, "best_name": self.best_name,
                     "best_model": self.best_model}, path)

    @staticmethod
    def load(path: str | Path) -> "MLFramework":
        bundle = joblib.load(path)
        instance = MLFramework(task=bundle["task"])
        instance.target = bundle["target"]
        instance.feature_names = bundle["feature_names"]
        instance.best_name = bundle["best_name"]
        instance.best_model = bundle["best_model"]
        instance.models = {instance.best_name: instance.best_model}
        return instance
