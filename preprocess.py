import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
df = pd.read_csv("water_potability.csv")
X, y = df[FEATURES], df["Potability"]

# 1. Stratified 80/20 split
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
print("Train:", Xtr.shape, " Test:", Xte.shape)
print("Potable share  train:", round(ytr.mean(), 3), " test:", round(yte.mean(), 3))

# 2. Fill missing values with the median (learned from training data only)
imputer = SimpleImputer(strategy="median")
Xtr_i = imputer.fit_transform(Xtr)
Xte_i = imputer.transform(Xte)
print("Missing in train before:", int(Xtr.isna().sum().sum()),
      " after:", int(pd.DataFrame(Xtr_i).isna().sum().sum()))
print(pd.Series(imputer.statistics_, index=FEATURES).round(2)[["ph", "Sulfate", "Trihalomethanes"]])

# 3. Scale every feature to mean 0, standard deviation 1
scaler = StandardScaler()
Xtr_s = scaler.fit_transform(Xtr_i)
Xte_s = scaler.transform(Xte_i)
print("Train means ~0:", Xtr_s.mean(axis=0).round(2))
print("Train stds  ~1:", Xtr_s.std(axis=0).round(2))