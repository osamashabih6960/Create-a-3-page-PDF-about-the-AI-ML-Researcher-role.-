import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from joblib import load

# assume best model saved as models/best_model.joblib
model = load('best_model.joblib')  # see next step for saving

# if pipeline: access classifier
clf = model.named_steps['clf']
X_train = pd.read_csv('X_train.csv')

importances = clf.feature_importances_
feat_names = X_train.columns
feat_imp = pd.Series(importances, index=feat_names).sort_values(ascending=False).head(20)

plt.figure(figsize=(8,6))
sns.barplot(x=feat_imp.values, y=feat_imp.index)
plt.title("Top 20 feature importances")
plt.tight_layout()
plt.show()
