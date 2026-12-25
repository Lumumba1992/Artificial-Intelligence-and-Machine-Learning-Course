"""Example: train and evaluate a churn classifier on Customer Churn.csv."""

import pandas as pd

from ml_framework import MLFramework


if __name__ == "__main__":
    data = pd.read_csv("Customer Churn.csv")
    framework = MLFramework(task="classification", random_state=42)
    comparison = framework.fit(data, target="Churn")
    print("Cross-validation comparison (weighted F1):")
    print(comparison.to_string(index=False))
    print("\nHeld-out test metrics:")
    for metric, value in framework.evaluate().items():
        print(f"{metric}:\n{value}" if isinstance(value, (str, list)) else f"{metric}: {value}")
    framework.save("churn_model.joblib")
    print("\nSaved best model to churn_model.joblib")
