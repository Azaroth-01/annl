# --- Cell Change ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Data Creation
Data = {
    "Student_ID": [101,102,103,104,105,106,107,108,109,110],
    "Gender": ["Male","Female","Female","Male","Female","Male","Male","Female","Male","Female"],
    "Study_Hours": [2,5,3,8,np.nan,6,4,10,1,3],
    "Attendance": [75,88,90,95,85,110,70,65,80,78],
    "Internal_Marks": [20,25,18,30,22,28,15,40,10,21],
    "External_Marks": [45,50,40,60,48,55,35,70,30,44]
}

new_df = pd.DataFrame(Data)
display(new_df)

# --- Cell Change ---
# Handling Missing Values in Study_Hours
new_df['Study_Hours'] = new_df['Study_Hours'].fillna(0).astype(int)
display(new_df)

# --- Cell Change ---
# Correcting Attendance Outliers/Types
# Note: Changing 110 (index 5) to the median value
new_df['Attendance'] = new_df['Attendance'].astype(float)
attendance_median = new_df['Attendance'].median()
new_df.loc[5, 'Attendance'] = attendance_median

# Ensure type consistency
new_df['Attendance'] = new_df['Attendance'].fillna(0).astype(int)
display(new_df)

# --- Cell Change ---
# Categorical Mapping
new_df['Gender'] = new_df['Gender'].map({'Male':0, 'Female':1})
display(new_df)

# --- Cell Change ---
# Outlier Visualization
plt.figure(figsize=(12,6))
sns.boxplot(data=new_df[['Study_Hours','Attendance', 'Internal_Marks', 'External_Marks']])
plt.title("Boxplot for Outlier Detection")
plt.show()

# --- Cell Change ---
# Outlier Detection Logic (IQR Method)
def detect_outliers_iqr(df, columns):
    outliers_indices = []
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)].index
        outliers_indices.extend(outliers)
        print(f'Column {col}: Lower Bound={lower_bound}, Upper Bound={upper_bound}')
    return list(set(outliers_indices))

numerical_cols = ['Study_Hours', 'Attendance', 'Internal_Marks', 'External_Marks']
outlier_rows = detect_outliers_iqr(new_df, numerical_cols)

print("\nRows with potential outliers:")
display(new_df.iloc[outlier_rows])

# --- Cell Change ---
# Data Transformation (Log Scale)
new_df['Log_External_Marks'] = np.log1p(new_df['External_Marks'])

plt.figure(figsize=(12,5))

# Plot Original
plt.subplot(1,2,1)
sns.histplot(new_df['External_Marks'], kde=True)
plt.title('Original External Marks Distribution')

# Plot Transformed
plt.subplot(1,2,2)
sns.histplot(new_df['Log_External_Marks'], kde=True, color='orange')
plt.title('Log Transformed External Marks')

plt.tight_layout()
plt.show()

# --- Cell Change ---
# Final Comparison
display(new_df[['External_Marks', 'Log_External_Marks']].head())
