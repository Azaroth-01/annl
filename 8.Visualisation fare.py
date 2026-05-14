# --- Cell Change ---
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Load the titanic dataset
titanic = sns.load_dataset('titanic')

# Display the first few rows and basic information
print("First 5 rows of the Titanic dataset:")
display(titanic.head())

print("\nInformation about the Titanic dataset:")
titanic.info()

# --- Cell Change ---
# SECTION A: Distribution Plots
# Histograms provide a view of the density of continuous variables like Fare and Age.

# a. Histogram of Ticket Fares
plt.figure(figsize=(10, 5))
sns.histplot(titanic['fare'], bins=30, kde=True)
plt.title('Distribution of Ticket Fares')
plt.show()

# b. Histogram for Age
plt.figure(figsize=(10, 5))
sns.histplot(titanic['age'].dropna(), kde=True, bins=30, color='orange')
plt.title('Distribution of Age')
plt.show()

# c. Joint Plot (Fare vs Age)
# Combines bivariate scatter plots with univariate histograms
sns.jointplot(x='age', y='fare', data=titanic, kind='scatter', height=7)
plt.suptitle('Joint Plot of Age and Fare', y=1.02)
plt.show()

# d. Rug Plot
plt.figure(figsize=(10, 2))
sns.rugplot(titanic['fare'], height=0.5)
plt.title('Rug Plot of Fare')
plt.show()

# --- Cell Change ---
# SECTION B: Categorical Plots
# Used to compare variables across different categories (Class, Sex, etc.)

# a. Bar Plot (Average Survival Rate by Class)
plt.figure(figsize=(8, 5))
sns.barplot(x='pclass', y='survived', data=titanic, palette='viridis', hue='pclass', legend=False)
plt.title('Survival Rate by Class')
plt.show()

# b. Count Plot (Total Passengers by Sex)
plt.figure(figsize=(8, 5))
sns.countplot(x='sex', data=titanic, palette='pastel', hue='sex', legend=False)
plt.title('Passenger Count by Sex')
plt.show()

# c. Box Plot (Outliers and Quartiles of Fare by Class)
plt.figure(figsize=(10, 6))
sns.boxplot(x='pclass', y='fare', data=titanic, palette='magma', hue='pclass', legend=False)
plt.title('Fare Distribution by Class (Box Plot)')
plt.show()

# d. Violin Plot (Density and Distribution of Age by Sex)
plt.figure(figsize=(10, 6))
sns.violinplot(x='sex', y='age', data=titanic, palette='coolwarm', hue='sex', legend=False)
plt.title('Age Distribution by Sex (Violin Plot)')
plt.show()

# --- Cell Change ---
# SECTION C: Advanced Categorical Plots
# Strip and Swarm plots help visualize every individual data point.

# a. Strip Plot
plt.figure(figsize=(10, 6))
sns.stripplot(x='pclass', y='fare', data=titanic, palette='dark', hue='pclass', legend=False, jitter=True)
plt.title('Strip Plot: Fare by Class')
plt.show()

# b. Swarm Plot
# Points are adjusted so they don't overlap, providing a better view of distribution density
plt.figure(figsize=(10, 6))
sns.swarmplot(x='sex', y='age', data=titanic, palette='muted', hue='sex', legend=False, size=3)
plt.title('Swarm Plot: Age by Sex')
plt.show()

# --- Cell Change ---
# SECTION D: Matrix Plots
# Used to find patterns and correlations within the numerical data.

# a. Heat Map (Correlation Matrix)
plt.figure(figsize=(10, 8))
numeric_corr = titanic.select_dtypes(include=['number']).corr()
sns.heatmap(numeric_corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Correlation Heatmap')
plt.show()

# b. Cluster Map
# Performs hierarchical clustering on the correlation matrix
sns.clustermap(numeric_corr, annot=True, cmap='coolwarm', fmt='.2f')
plt.show()
