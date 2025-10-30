import pandas as pd

# 1) load
df = pd.read_csv('customer_data.csv')

# 2) quick inspect
print("Rows,Cols:", df.shape)
print(df.head())
print(df.info())
print(df.describe(include='all'))
