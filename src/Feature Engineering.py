import pandas as pd
import numpy as np

df = pd.read_csv('customer_data_cleaned.csv')

# Example: tenure from signup_date
if 'signup_date' in df.columns:
    df['tenure_months'] = (pd.to_datetime('today') - pd.to_datetime(df['signup_date'])).dt.days / 30
    df['tenure_months'] = df['tenure_months'].fillna(df['tenure_months'].median())

# Binary flag example
df['is_long_tenure'] = (df['tenure_months'] > 12).astype(int)

# Interaction example: monthly_charges * tenure
if 'monthly_charges' in df.columns and 'tenure_months' in df.columns:
    df['lifetime_value_est'] = df['monthly_charges'] * df['tenure_months']

# One-hot encoding for categorical features (careful with high cardinality)
cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Save features
df.to_csv('customer_data_features.csv', index=False)
print("Features saved:", df.shape)
