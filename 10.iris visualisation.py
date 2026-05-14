# --- Cell Change ---
# 1. Imports and Data Loading
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the built-in dataset directly from seaborn
# Note: Standard datasets use 'species' and underscores for column names.
df = sns.load_dataset('iris')

# --- Cell Change ---
# 2. Basic Data Inspection
print("--- Info ---")
df.info()

print("\n--- Descriptive Statistics ---")
display(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# Checking class balance
print("\n--- Species Value Counts ---")
print(df.value_counts("species"))

# --- Cell Change ---
# 3. Categorical and Basic Bivariate Analysis
# Count plot for species frequency
plt.figure(figsize=(6, 4))
sns.countplot(x="species", data=df, palette="muted", hue="species", legend=False)
plt.title("Frequency of Species")
plt.show()

# Scatter plot: Sepal Dimensions
plt.figure(figsize=(7, 5))
sns.scatterplot(x='sepal_length', y='sepal_width', hue="species", data=df, s=70)
plt.legend(bbox_to_anchor=(1, 1), loc='upper left')
plt.title("Sepal Dimensions by Species")
plt.tight_layout()
plt.show()

# Scatter plot: Petal Dimensions
plt.figure(figsize=(7, 5))
sns.scatterplot(x='petal_length', y='petal_width', hue="species", data=df, s=70)
plt.legend(bbox_to_anchor=(1, 1), loc='upper left')
plt.title("Petal Dimensions by Species")
plt.tight_layout()
plt.show()

# --- Cell Change ---
# 4. Distribution Analysis
# Pairplot for an overview of all features and their relationships
sns.pairplot(df, hue="species", height=2, palette="bright")
plt.show()

# Individual Histograms for each feature
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes[0, 0].set_title("Sepal Length")
axes[0, 0].hist(df['sepal_length'], bins=10, color='skyblue', edgecolor='black')

axes[0, 1].set_title("Sepal Width")
axes[0, 1].hist(df['sepal_width'], bins=10, color='lightgreen', edgecolor='black')

axes[1, 0].set_title("Petal Length")
axes[1, 0].hist(df['petal_length'], bins=10, color='coral', edgecolor='black')

axes[1, 1].set_title("Petal Width")
axes[1, 1].hist(df['petal_width'], bins=10, color='plum', edgecolor='black')

plt.tight_layout()
plt.show()

# Smoothed distributions (KDE Plots)
for feature in ["sepal_length", "sepal_width", "petal_length", "petal_width"]:
    plot = sns.FacetGrid(df, hue="species", height=4, aspect=1.5)
    plot.map(sns.kdeplot, feature, fill=True).add_legend()
    plt.title(f"Density Distribution of {feature.replace('_', ' ').title()}")
plt.show()

# --- Cell Change ---
# 5. Correlation Analysis
numeric_df = df.select_dtypes(include=['float64', 'int64'])
correlation_matrix = numeric_df.corr(method='pearson')

print("\n--- Correlation Matrix ---")
display(correlation_matrix)

# Heatmap visualization of feature relationships
plt.figure(figsize=(7, 5))
sns.heatmap(correlation_matrix, annot=True, cmap='RdYlGn', fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.show()

# --- Cell Change ---
# 6. Outlier Detection (Variety Comparison)
def graph(y_var):
    sns.boxplot(x="species", y=y_var, data=df)

plt.figure(figsize=(10, 8))
plt.subplot(221); graph('sepal_length')
plt.subplot(222); graph('sepal_width')
plt.subplot(223); graph('petal_length')
plt.subplot(224); graph('petal_width')
plt.tight_layout()
plt.show()

# --- Cell Change ---
# 7. Outlier Removal using IQR
# Specifically targeting 'sepal_width' where standard outliers exist

plt.figure(figsize=(6, 4))
sns.boxplot(x='sepal_width', data=df, color='lightblue')
plt.title("Sepal Width BEFORE Outlier Removal")
plt.show()

# Calculate IQR bounds
Q1 = np.percentile(df['sepal_width'], 25)
Q3 = np.percentile(df['sepal_width'], 75)
IQR = Q3 - Q1

print("\n--- Outlier Removal Info ---")
print(f"Old Shape: {df.shape}")

# Define Bounds
upper_bound = Q3 + 1.5 * IQR
lower_bound = Q1 - 1.5 * IQR

# Remove values outside the 1.5 * IQR range
df_cleaned = df[(df['sepal_width'] >= lower_bound) & (df['sepal_width'] <= upper_bound)]

print(f"New Shape: {df_cleaned.shape}")

# Comparison Boxplot
plt.figure(figsize=(6, 4))
sns.boxplot(x='sepal_width', data=df_cleaned, color='lightgreen')
plt.title("Sepal Width AFTER Outlier Removal")
plt.show()
