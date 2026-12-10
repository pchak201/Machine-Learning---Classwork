import pandas as pd

df = pd.read_csv("ML_CLASS/uncleaned_data.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())