import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load the dataset
dataset = sns.load_dataset('titanic')

# 2. Clean the data SAFELY
# Instead of dropping every row with any missing data (which destroys the dataset),
# we only drop rows where 'age' or 'embarked' is missing.
df_clean = dataset.dropna(subset=['age', 'embarked'])


# --- PLOT 1: The Required Box Plot ---
plt.figure(figsize=(8, 5))
sns.boxplot(x='sex', y='age', hue='survived', data=df_clean)
plt.title('1. Box Plot: Age Distribution by Gender and Survival')
plt.show()


# --- PLOT 2: The Violin Plot (Advanced Box Plot) ---
# A violin plot combines a box plot with a kernel density estimate to show the "shape" of the data.
plt.figure(figsize=(8, 5))
sns.violinplot(x='sex', y='age', hue='survived', data=df_clean, split=True)
plt.title('2. Violin Plot: Density of Age by Gender and Survival')
plt.show()


# --- PLOT 3: The Swarm Plot (Raw Data Points) ---
# A swarm plot shows every single passenger as a dot without letting them overlap.
plt.figure(figsize=(8, 5))
# Using a neutral color plot as a base, overlaying the swarm plot on top looks very professional
sns.violinplot(x='sex', y='age', data=df_clean, color='lightgray', inner=None) 
sns.swarmplot(x='sex', y='age', hue='survived', data=df_clean, size=4)
plt.title('3. Swarm Plot: Individual Passenger Distribution')
plt.show()


# --- PLOT 4: The Bar Plot (Averages) ---
# Let's show that you know how to plot other statistics, like the average fare paid.
plt.figure(figsize=(8, 5))
sns.barplot(x='sex', y='fare', hue='survived', data=df_clean, estimator=np.mean)
plt.title('4. Bar Plot: Average Fare Paid by Gender and Survival')
plt.ylabel('Average Fare')
plt.show()
