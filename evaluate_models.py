import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             classification_report, ConfusionMatrixDisplay, RocCurveDisplay)

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
df = pd.read_csv("water_potability.csv")
X, y = df[FEATURES], df["Potability"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
}
fitted = {name: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m).fit(Xtr, ytr)
          for name, m in models.items()}

# 1. Metrics table (test set)
rows = []
for name, pipe in fitted.items():
    pred, prob = pipe.predict(Xte), pipe.predict_proba(Xte)[:, 1]
    rows.append({"Model": name, "Accuracy": accuracy_score(yte, pred), "Precision": precision_score(yte, pred),
                 "Recall": recall_score(yte, pred), "F1": f1_score(yte, pred), "ROC-AUC": roc_auc_score(yte, prob)})
print(pd.DataFrame(rows).set_index("Model").round(3))

rf = fitted["Random Forest"]
print("\nRandom Forest classification report")
print(classification_report(yte, rf.predict(Xte), target_names=["Not potable", "Potable"]))

# 2. Confusion matrix
ConfusionMatrixDisplay.from_estimator(rf, Xte, yte, display_labels=["Not potable", "Potable"], cmap="Blues")
plt.title("Random Forest - confusion matrix")
plt.savefig("confusion_matrix.png", dpi=150)
plt.show()

# 3. ROC curves
fig, ax = plt.subplots()
for name, pipe in fitted.items():
    RocCurveDisplay.from_estimator(pipe, Xte, yte, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess")
ax.legend()
plt.title("ROC curves")
plt.savefig("roc_curves.png", dpi=150)
plt.show()

# 4. Feature importance
imp = pd.Series(rf[-1].feature_importances_, index=FEATURES).sort_values()
print("\nRandom Forest feature importance")
print(imp.sort_values(ascending=False).round(3))
imp.plot.barh(title="Random Forest - feature importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()