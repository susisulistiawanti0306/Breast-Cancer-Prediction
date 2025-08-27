# Import library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load a dataset from sklearn (if you don’t have a CSV file)
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add a target diagnosis column (0 = malignant, 1 = benign)
df['diagnosis'] = data.target
df['diagnosis'] = df['diagnosis'].map({0: 'malignant', 1: 'benign'})

# Clean column names to remove spaces
df.columns = df.columns.str.strip().str.replace(' ', '_').str.replace('(', '').str.replace(')', '')


# 1. Descriptive Statistics
print("Statistik Deskriptif:")



# 2. Correlation Heatmap
correlation_matrix=df.select_dtypes(include='number').corr()
plt.figure(figsize=(12,12))
sns.heatmap(correlation_matrix,annot=True, fmt='.2f', cmap='coolwarm', square=True, linewidths=0.5)
plt.title('Correlation Heatmap Between Features',fontsize=18)
plt.tight_layout()
plt.show()


# 3. Boxplot for Several Important Features
features = ['mean_radius', 'mean_texture', 'mean_perimeter', 'mean_area', 'mean_smoothness']

for feature in features:
    plt.figure(figsize=(6, 4))
    sns.boxplot(x='diagnosis', y=feature, data=df)
    plt.title(f"Boxplot of {feature} by diagnosis")
    plt.tight_layout()
    plt.show()