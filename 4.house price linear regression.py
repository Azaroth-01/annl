# --- Cell Change ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Load the dataset
# Assuming the file name is Housing.csv based on the features
df = pd.read_csv("Housing.csv")

# --- Cell Change ---
# Exploratory Data Analysis (EDA)
print("Data Head:")
display(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nData Types:")
print(df.dtypes)

print("\nShape and Info:")
print(df.shape)
df.info()

# --- Cell Change ---
# Categorical Encoding
# Converting Yes/No binary columns to 1/0
binary_columns = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea'
]

for col in binary_columns:
    df[col] = df[col].map({'yes': 1, 'no': 0})
    
# Encoding furnishingstatus (categorical with multiple levels)
le = LabelEncoder()
df['furnishingstatus'] = le.fit_transform(df['furnishingstatus'])

print("Encoded Data Preview:")
display(df.head())

# --- Cell Change ---
# Feature Scaling
scaler = StandardScaler()
features = df.drop("price", axis=1)
y = df["price"]

# Standardize features to have mean=0 and variance=1
X_scaled = scaler.fit_transform(features)

print("Scaled Features Array:")
print(X_scaled[:2]) # Displaying first 2 rows

# --- Cell Change ---
# Model Splitting and Training
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# --- Cell Change ---
# Model Prediction and Coefficients
y_pred = model.predict(X_test)

print("Model Intercept:", model.intercept_)
print("\nModel Coefficients:")
for feat, coef in zip(features.columns, model.coef_):
    print(f"{feat}: {coef}")

# --- Cell Change ---
# Evaluation Metrics
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R2 Score (Variance Explained): {r2:.4f}")

# --- Cell Change ---
# Visualization
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.6, color='darkcyan')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) # Diagonal line
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted House Prices")
plt.show()

# --- Cell Change ---
# Result Comparison Table
results = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred.round(2)
})
    
display(results.head(10))
