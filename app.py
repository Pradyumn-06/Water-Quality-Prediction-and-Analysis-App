import os

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "water_potability.csv")
MODEL_PATH = os.path.join(BASE_DIR, "water_model_v2.pkl")

# Works with either "templates" (correct) or your current "templetes" folder
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")
if not os.path.isdir(TEMPLATE_DIR):
    TEMPLATE_DIR = os.path.join(BASE_DIR, "templetes")

app = Flask(__name__, template_folder=TEMPLATE_DIR)

FEATURES = [
    "ph", "Hardness", "Solids", "Chloramines", "Sulfate",
    "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity",
]


def train_and_save():
    """Try several models with hyperparameter search, keep the best one."""
    df = pd.read_csv(CSV_PATH)
    X = df[FEATURES]
    y = df["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Random Forest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "clf__n_estimators": [300, 500, 800],
                "clf__max_depth": [None, 10, 15, 20],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2"],
            },
        ),
        "Extra Trees": (
            ExtraTreesClassifier(random_state=42, n_jobs=-1),
            {
                "clf__n_estimators": [300, 500, 800],
                "clf__max_depth": [None, 10, 15, 20],
                "clf__min_samples_leaf": [1, 2, 4],
                "clf__max_features": ["sqrt", "log2"],
            },
        ),
        "Gradient Boosting": (
            HistGradientBoostingClassifier(random_state=42),
            {
                "clf__learning_rate": [0.03, 0.05, 0.1],
                "clf__max_depth": [3, 5, None],
                "clf__max_leaf_nodes": [15, 31, 63],
                "clf__l2_regularization": [0, 1, 5],
            },
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_name, best_model, best_cv = None, None, 0.0

    for name, (estimator, params) in candidates.items():
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", estimator),
        ])
        search = RandomizedSearchCV(
            pipe, params, n_iter=15, cv=cv, scoring="accuracy",
            random_state=42, n_jobs=-1,
        )
        search.fit(X_train, y_train)
        print(f"{name}: CV accuracy = {search.best_score_:.2%}")
        if search.best_score_ > best_cv:
            best_name, best_model, best_cv = name, search.best_estimator_, search.best_score_

    accuracy = accuracy_score(y_test, best_model.predict(X_test))
    print(f"Best model: {best_name} | Test accuracy: {accuracy:.2%}")

    joblib.dump({"model": best_model, "accuracy": accuracy, "name": best_name}, MODEL_PATH)
    return best_model, accuracy, best_name


def load_model():
    if os.path.exists(MODEL_PATH):
        data = joblib.load(MODEL_PATH)
        return data["model"], data["accuracy"], data["name"]
    return train_and_save()


model, model_accuracy, model_name = load_model()


@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html", features=FEATURES, values={}, result=None,
        accuracy=model_accuracy, model_name=model_name,
    )


@app.route("/predict", methods=["POST"])
def predict():
    values = {}
    row = []
    for f in FEATURES:
        raw = request.form.get(f, "").strip()
        values[f] = raw
        try:
            row.append(float(raw))
        except ValueError:
            row.append(np.nan)  # blank -> filled with median by the imputer

    X = pd.DataFrame([row], columns=FEATURES)
    pred = int(model.predict(X)[0])
    prob = float(model.predict_proba(X)[0][1])

    result = {
        "label": "Safe to drink (Potable)" if pred == 1 else "Not safe to drink (Not potable)",
        "potable": pred == 1,
        "probability": round(prob * 100, 1),
    }
    return render_template(
        "index.html", features=FEATURES, values=values, result=result,
        accuracy=model_accuracy, model_name=model_name,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)