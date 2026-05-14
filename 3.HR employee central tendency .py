# --- Cell Change ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# --- Cell Change ---
# SECTION 1: HR ATTRITION ANALYSIS
df_hr = pd.read_csv("HR-Employee-Attrition.csv")

print("HR Dataset Head:")
display(df_hr.head())
print("\nMissing Values:")
print(df_hr.isnull().sum())

# --- Cell Change ---
# Descriptive Statistics and Grouping
print("Summary Statistics:")
display(df_hr.describe())

grouped_income = df_hr.groupby('Attrition')["MonthlyIncome"]
summary_stats = grouped_income.agg(
    Mean = "mean",
    Median = "median",
    Minimum = "min",
    Maximum = "max",
    Standard_Deviation = 'std'
)
print("\nIncome Stats by Attrition:")
print(summary_stats)

# --- Cell Change ---
# Encoding Categorical Variables (HR Dataset)
# Custom mapping for Business Travel
df_hr["BusinessTravel_encode"] = df_hr["BusinessTravel"].map({
    "Non-Travel": 0,
    "Travel_Rarely": 1,
    "Travel_Frequently": 2
})

# One-Hot Encoding via Get Dummies
business_travel_dummies = pd.get_dummies(df_hr["BusinessTravel"], prefix="BusinessTravel")
df_hr = pd.concat([df_hr, business_travel_dummies], axis=1)

# Cleanup: Removing the dummies to match your logic, and mapping target
df_hr.drop(columns=["BusinessTravel_Non-Travel", "BusinessTravel_Travel_Frequently", "BusinessTravel_Travel_Rarely"], inplace=True)
df_hr["Attrition"] = df_hr["Attrition"].map({"Yes": 1, "No": 0})

print("Average Age by Department:")
print(df_hr.groupby("Department")["Age"].mean())

# --- Cell Change ---
# SECTION 2: IRIS DATASET LOADING & EXPLORATION
from sklearn.datasets import load_iris
iris = load_iris()
x_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
y_iris = pd.Series(iris.target, name="target")
df_iris = pd.concat([x_iris, y_iris], axis=1)

print("Iris Data Info:")
print(df_iris.shape)
display(df_iris.sample(5))

# --- Cell Change ---
# Iris Slicing and Selection Examples
print("Iloc Example (Row 5):")
display(df_iris.iloc[5])

print("\nSlicing first 4 rows:")
display(df_iris[0:4])

print("\nFirst 3 columns:")
display(df_iris.iloc[:, :3])

# --- Cell Change ---
# IRIS MODELING: Preprocessing and Splitting
# Define features and target
X = df_iris.drop(columns=["target"])
y = df_iris["target"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Cell Change ---
# IRIS MODELING: Training and Evaluation
model = LogisticRegression(max_iter=200)
model.fit(X_train_scaled, y_train)

# Predictions
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"Logistic Regression Accuracy: {accuracy * 100:.2f}%")

# --- Cell Change ---
# Final Comparison Table
results = pd.DataFrame({
    "Predicted": y_pred,
    "Actual": y_test.values
})
print("Comparison of first 10 Results:")
display(results.head(10))
