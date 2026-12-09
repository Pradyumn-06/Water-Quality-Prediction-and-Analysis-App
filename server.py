import os
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
# Indicative guideline limits - edit as needed
GUIDE = {"ph": (6.5, 8.5), "Hardness": (0, 300), "Solids": (0, 500), "Chloramines": (0, 4),
         "Sulfate": (0, 250), "Conductivity": (0, 400), "Organic_carbon": (0, 4),
         "Trihalomethanes": (0, 80), "Turbidity": (0, 5)}

# ---- load data and train models once, at startup ----
df = pd.read_csv(os.path.join(HERE, "water_potability.csv"))
X, y = df[FEATURES], df["Potability"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
fitted, metrics = {}, []
for name, m in MODELS.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m).fit(Xtr, ytr)
    pred, prob = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
    metrics.append({"model": name, "accuracy": round(accuracy_score(yte, pred), 3),
                    "f1": round(f1_score(yte, pred), 3), "auc": round(roc_auc_score(yte, prob), 3)})
    fitted[name] = pipe

rf = fitted["Random Forest"][-1]
importance = sorted(zip(FEATURES, rf.feature_importances_.round(3).tolist()), key=lambda t: -t[1])
FEATS = [{"name": f, "min": round(float(df[f].min()), 2), "max": round(float(df[f].max()), 2),
          "median": round(float(df[f].median()), 2), "lo": GUIDE[f][0], "hi": GUIDE[f][1]} for f in FEATURES]

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html", feats=FEATS, metrics=metrics, importance=importance,
                           models=list(fitted), total=len(df),
                           n0=int((y == 0).sum()), n1=int((y == 1).sum()))


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    model = fitted.get(data.get("model"), fitted["Random Forest"])
    row = pd.DataFrame([{f: float(data["values"][f]) for f in FEATURES}])
    p = float(model.predict_proba(row)[0, 1])
    flags = [{"name": f, "value": float(row[f][0]), "ok": GUIDE[f][0] <= float(row[f][0]) <= GUIDE[f][1]}
             for f in FEATURES]
    return jsonify(probability=round(p, 4), potable=p >= 0.5, flags=flags)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)