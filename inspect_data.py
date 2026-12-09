import pandas as pd

pd.set_option("display.max_columns", None)
df = pd.read_csv("water_potability.csv")

print(df.shape)                       # rows, columns
print(df.head())                      # first 5 rows
print(df.isna().sum())                # missing values per column
print(df["Potability"].value_counts())  # class balance