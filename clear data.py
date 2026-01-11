import pandas as pd
df = pd.read_csv("training_data.csv", encoding="cp1252")
df=df[0:41]
print(df)
print(df.describe())