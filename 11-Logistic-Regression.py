import tensorflow as tf
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer

# Load Breast Cancer dataset
df = load_breast_cancer()

# Split dataset into training and testing data
# 80% → training data
# 20% → testing data
X_train, X_test, y_train, y_test = train_test_split(

    df.data,
    df.target,

    test_size=0.20,

    random_state=42
)

# ---------------------------------------------------------
# Data Preprocessing
# ---------------------------------------------------------

# Create scaler object
sc = StandardScaler()

# fit_transform():
# 1. Learn mean and standard deviation
# 2. Scale training data
X_train = sc.fit_transform(X_train)

# Only transform test data
# Do not fit again
X_test = sc.transform(X_test)

# ---------------------------------------------------------
# Create Neural Network Model
# ---------------------------------------------------------

model = tf.keras.models.Sequential([

    # Input layer
    tf.keras.Input(shape=(X_train.shape[1],)),

    # Dense output layer
    # 1 neuron for binary classification
    # Sigmoid activation gives output between 0 and 1
    tf.keras.layers.Dense(1, activation='sigmoid')
])

# ---------------------------------------------------------
# Compile Model
# ---------------------------------------------------------

model.compile(

    # Optimizer updates weights
    optimizer='adam',

    # Loss function for binary classification
    loss='binary_crossentropy',

    # Performance metric
    metrics=['accuracy']
)

# ---------------------------------------------------------
# Train the Model
# ---------------------------------------------------------

model.fit(

    X_train,
    y_train,

    # Number of training iterations
    epochs=5
)

# ---------------------------------------------------------
# Predict Output
# ---------------------------------------------------------

# Predict probabilities for test data
y_pred = model.predict(X_test)

# ---------------------------------------------------------
# Evaluate Model
# ---------------------------------------------------------

# Returns:
# 1. Test loss
# 2. Test accuracy
test_loss, test_accuracy = model.evaluate(

    X_test,
    y_test
)

# Print final accuracy
print("Accuracy is", test_accuracy)


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a simple
# Backpropagation Neural Network using TensorFlow.
#
# The Breast Cancer dataset is used
# for binary classification.
#
# Steps performed:
# 1. Load dataset
# 2. Split into training and testing data
# 3. Normalize data using StandardScaler
# 4. Create neural network model
# 5. Compile the model
# 6. Train the model using backpropagation
# 7. Predict outputs for test data
# 8. Evaluate model accuracy
#
# The sigmoid activation function is used
# because the output is binary:
# Cancer or No Cancer.
#
# TensorFlow is used for deep learning,
# and Scikit-learn is used for preprocessing.
# ---------------------------------------------------------