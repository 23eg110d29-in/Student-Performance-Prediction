import pandas as pd

df = pd.read_csv("students.csv")

print(df.head())

print("\nShape of Dataset:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)