# --- Cell Change ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score

# Load Dataset
data = pd.read_csv("Age vs Salary - Ads.csv")

# --- Cell Change ---
# Initial Exploration
print("Dataset Head:")
display(data.head())

print("\nData Info:")
data.info()

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDescriptive Statistics:")
display(data.describe())

# --- Cell Change ---
# Feature Selection
# X = Independent Variables (Age, Salary), Y = Target (Purchased)
X = data[['Age', 'EstimatedSalary']]
Y = data['Purchased']

# --- Cell Change ---
# Train-Test Split
# Splitting 80% for training and 20% for testing
xtrain, xtest, ytrain, ytest = train_test_split(X, Y, test_size=0.2, random_state=0)

# --- Cell Change ---
# Feature Scaling
# Essential for Logistic Regression to ensure Salary doesn't dominate Age
sc = StandardScaler()
xtrain = sc.fit_transform(xtrain)
xtest = sc.transform(xtest)

# --- Cell Change ---
# Model Training
model = LogisticRegression()
model.fit(xtrain, ytrain)

# --- Cell Change ---
# Prediction and Evaluation
y_pred = model.predict(xtest)

print("--- Evaluation Metrics ---")
print("Confusion Matrix:\n", confusion_matrix(ytest, y_pred))
print(f"Accuracy:  {accuracy_score(ytest, y_pred):.4f}")
print(f"Precision: {precision_score(ytest, y_pred):.4f}")
print(f"Recall:    {recall_score(ytest, y_pred):.4f}")

# --- Cell Change ---
# Data Visualization
plt.figure(figsize=(10, 6))
plt.scatter(data['Age'], data['EstimatedSalary'], c=data['Purchased'], cmap='winter', alpha=0.7)
plt.colorbar(label='Purchased (0=No, 1=Yes)')
plt.xlabel("Age")
plt.ylabel("Estimated Salary")
plt.title("Visualizing Age vs Salary (Purchase Clusters)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()
