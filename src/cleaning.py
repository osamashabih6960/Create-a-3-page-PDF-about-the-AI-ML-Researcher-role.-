import pandas as pd
import numpy as np

df = pd.read_csv('customer_data.csv')

# 1. drop exact duplicates
df = df.drop_duplicates()

# 2. parse date columns if present
if 'signup_date' in df.columns:
    df['signup_date'] = pd.to_datetime(df['signup_date'], errors='coerce')

# 3. basic missing value strategy (example)
# numeric: fill with median, categorical: fill with 'Unknown'
num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()

# avoid touching label
if 'churn' in num_cols:
    num_cols.remove('churn')

df[num_cols] = df[num_cols].fillna(df[num_cols].median())
df[cat_cols] = df[cat_cols].fillna('Unknown')

# 4. simple outlier clipping (optionally)
for c in num_cols:
    lower = df[c].quantile(0.01)
    upper = df[c].quantile(0.99)
    df[c] = df[c].clip(lower, upper)

# save cleaned
df.to_csv('customer_data_cleaned.csv', index=False)
print("Cleaned saved. Shape:", df.shape)
