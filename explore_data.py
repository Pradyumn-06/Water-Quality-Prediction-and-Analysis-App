import pandas as pd
import matplotlib.pyplot as plt

FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
df = pd.read_csv("water_potability.csv")

# 1. Correlation of each feature with Potability
print(df.corr()["Potability"].drop("Potability").sort_values().round(3))

# 2. Class balance
df["Potability"].value_counts().plot.bar(color=["#c0504d", "#4f81bd"])
plt.title("Class balance (0 = not potable, 1 = potable)")
plt.xticks(rotation=0)
plt.savefig("eda_balance.png", dpi=150)
plt.show()

# 3. Feature distributions by class
fig, axs = plt.subplots(3, 3, figsize=(12, 9))
for ax, f in zip(axs.ravel(), FEATURES):
    for k, label in [(0, "Not potable"), (1, "Potable")]:
        ax.hist(df.loc[df.Potability == k, f].dropna(), bins=30, alpha=0.6, label=label)
    ax.set_title(f)
axs[0, 0].legend()
plt.tight_layout()
plt.savefig("eda_distributions.png", dpi=150)
plt.show()

# 4. Correlation heatmap
corr = df.corr()
plt.figure(figsize=(7, 6))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
plt.colorbar()
plt.title("Correlation heatmap")
plt.tight_layout()
plt.savefig("eda_heatmap.png", dpi=150)
plt.show()