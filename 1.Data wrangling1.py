# --- Cell Change ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import preprocessing

# Load the dataset
df = pd.read_csv("Iris.csv") #to find filepath use ls ~/Desktop/Iris.csv

# --- Cell Change ---
# Initial Data Inspection
print("Tail of dataset:")
print(df.tail(6))
print("\nHead of dataset:")
print(df.head(5))

# --- Cell Change ---
# Data Integrity and Cleaning
print("Checking for Nulls:")
print(df.isnull().sum())

# Removing duplicates
df = df.drop_duplicates()

# Structural Metadata
df.info()
print("\nDescriptive Statistics:")
print(df.describe())

# --- Cell Change ---
# Dimensionality and Types
print(f"Dimensions: {np.ndim(df)}")
print(f"Shape: {np.shape(df)}")
print(f"Total Size: {np.size(df)}")
print(f"\nColumn Data Types:\n{df.dtypes}")
print(f"\nIndex Info: {df.index}")

# --- Cell Change ---
# Data Slicing and Sampling
print("Slice (Rows 3+ and first 2 columns):")
print(df.iloc[3:, :2])

print("\nRandom Sample of 4 rows:")
print(df.sample(4))

print("\nSpecific Selection (Rows 2,8 and Cols 2 onwards):")
print(df.iloc[[2, 8], 2:])

# --- Cell Change ---
# Aggregate Operations
sepal_sum = df['SepalLengthCm'].sum()
sepal_means = df[['SepalLengthCm', 'SepalWidthCm']].mean()

print(f"Sum of Sepal Length: {sepal_sum}")
print("\nMeans of Sepal Dimensions:")
print(sepal_means)

# --- Cell Change ---
# Feature Scaling (Normalization)
x = df[['SepalLengthCm']].values.astype(float)
min_max_scaler = preprocessing.MinMaxScaler()

x_scaled = min_max_scaler.fit_transform(x)
df_normalized = pd.DataFrame(x_scaled)

print("Normalized Data (First 5 rows):")
print(df_normalized.head())

# --- Cell Change ---
# Visualization of Scaling Results
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Plot 1: Before normalization
ax1.scatter(range(len(x)), x, alpha=0.6, color='royalblue')
ax1.set_title("Before Normalization (Original)")
ax1.set_xlabel('Index')
ax1.set_ylabel('Value')
ax1.grid(True)

# Plot 2: After Normalization
ax2.scatter(range(len(x_scaled)), x_scaled, alpha=0.6, color='darkorange')
ax2.set_title("After Normalization (0 to 1)")
ax2.set_xlabel('Index')
ax2.set_ylabel('Scaled Value')
ax2.grid(True)

plt.tight_layout()
plt.show()

# --- Cell Change ---
# Categorical Encoding
print(f"Unique Species before encoding: {df['Species'].unique()}")

label_encoder = preprocessing.LabelEncoder()
df["Species"] = label_encoder.fit_transform(df['Species'])

print(f"Unique Species after encoding: {df['Species'].unique()}")

# Final view of the processed dataframe
df.head()
