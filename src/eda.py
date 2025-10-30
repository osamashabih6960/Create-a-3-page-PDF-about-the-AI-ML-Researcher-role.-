import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('customer_data_cleaned.csv')

# 1. target distribution
print(df['churn'].value_counts(normalize=True))

# 2. numeric distributions (first 5)
num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()
num_cols = [c for c in num_cols if c != 'churn'][:5]

for c in num_cols:
    plt.figure()
    sns.histplot(df[c], kde=True)
    plt.title(f'Distribution: {c}')
    plt.show()

# 3. churn vs numeric mean
for c in num_cols:
    print(df.groupby('churn')[c].mean())

# 4. categorical counts (top 3)
cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()[:3]
for c in cat_cols:
    plt.figure(figsize=(6,4))
    sns.countplot(data=df, x=c, hue='churn')
    plt.xticks(rotation=45)
    plt.title(f'{c} by churn')
    plt.show()
