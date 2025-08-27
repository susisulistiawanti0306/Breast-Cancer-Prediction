# Import library
import pandas as pd
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target


# 1. ANOVA F-Test (SelectKBest)
selector_f = SelectKBest(score_func=f_classif, k=10)
selector_f.fit(X, y)

scores_f = pd.DataFrame({
    'Feature': X.columns,
    'ANOVA_Score': selector_f.scores_
}).sort_values(by='ANOVA_Score', ascending=False)


# 2. Mutual Information
mi = mutual_info_classif(X, y)
scores_mi = pd.DataFrame({
    'Feature': X.columns,
    'Mutual_Info_Score': mi
}).sort_values(by='Mutual_Info_Score', ascending=False)


# 3. Random Forest Feature Importance
rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)
importances = pd.DataFrame({
    'Feature': X.columns,
    'RandomForest_Importance': rf.feature_importances_
}).sort_values(by='RandomForest_Importance', ascending=False)


# Combine the Results of All Methods
combined = scores_f.merge(scores_mi, on='Feature').merge(importances, on='Feature')
print(combined.sort_values(by='RandomForest_Importance', ascending=False))


# Visualization of Top 10 Features (Random Forest)
top_features = importances.head(10)

plt.figure(figsize=(8, 5))
sns.barplot(data=top_features, x='RandomForest_Importance', y='Feature')
plt.title("Top 10 Features Based on Random Forest Importance")
plt.tight_layout()
plt.show()