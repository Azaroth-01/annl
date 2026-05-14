# --- Cell Change ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

# Load dataset
data = pd.read_csv("Iris.csv")

# --- Cell Change ---
# Data Exploration
print("Dataset Head:")
display(data.head())

print("\nData Info:")
data.info()

print("\nInitial Shape:", data.shape)

# --- Cell Change ---
# Data Cleaning
# Drop the 'Id' column as it doesn't contribute to the model
data = data.drop('Id', axis=1)

print("Shape after dropping ID:", data.shape)
print("\nNull Values Check:")
print(data.isnull().sum())

# --- Cell Change ---
# Feature Encoding
# Converting the categorical 'Species' column into numerical values
le = LabelEncoder()
data['Species'] = le.fit_transform(data['Species'])

print("Unique classes after encoding:", data['Species'].unique())

# --- Cell Change ---
# Defining Features and Target
X = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']]
y = data['Species']

# Split the dataset into 80% Training and 20% Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Cell Change ---
# Feature Scaling
# Standardizing features by removing the mean and scaling to unit variance
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# --- Cell Change ---
# Model Training
# Using Gaussian Naive Bayes for classification
model = GaussianNB()
model.fit(X_train, y_train)

# --- Cell Change ---
# Prediction and Evaluation
y_pred = model.predict(X_test)

print("--- Model Performance Metrics ---")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred, average='micro'):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred, average='micro'):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
