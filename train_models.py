import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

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

fitted = {}
for name, m in models.items():
    pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), m)
    pipe.fit(Xtr, ytr)                       # training happens here
    fitted[name] = pipe
    print(f"{name:20s} train accuracy: {pipe.score(Xtr, ytr):.3f}   test accuracy: {pipe.score(Xte, yte):.3f}")

# Try one real test sample on all three models
sample = Xte.iloc[[0]]
print()
print(sample.round(2).to_string(index=False))
for name, pipe in fitted.items():
    print(f"{name:20s} P(potable) = {pipe.predict_proba(sample)[0, 1]:.3f}")
print("Actual label:", yte.iloc[0])