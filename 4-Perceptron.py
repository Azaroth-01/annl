import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# Load Iris dataset
iris = load_iris()

# Take only 2 features for 2D visualization
# Feature 0 = Sepal Length
# Feature 2 = Petal Length
X = iris.data[:, [0, 2]]

# Target labels
y = iris.target

# Convert to binary classification
# 0 = Setosa
# 1 = Other flower classes
y = np.where(y == 0, 0, 1)

# Initialize weights and bias
w = np.zeros(2)
b = 0

# Training parameters
lr = 0.1
epochs = 30

# Perceptron prediction function
def predict(x):

    # Weighted sum:
    # dot(x,w) + b
    # If result >= 0 → class 1
    # Else → class 0
    return np.where(np.dot(x, w) + b >= 0, 1, 0)

# Training loop
for _ in range(epochs):

    # Traverse all training samples
    for i in range(len(X)):

        # Predict output
        y_pred = predict(X[i])

        # Calculate error
        error = y[i] - y_pred

        # Update weights
        w[:] = w + lr * error * X[i]

        # Update bias
        b = b + lr * error

# Create grid for decision boundary
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5

y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5

# Create meshgrid points
xx, yy = np.meshgrid(

    np.arange(x_min, x_max, 0.05),

    np.arange(y_min, y_max, 0.05)
)

# Predict output for each grid point
Z = predict(np.c_[xx.ravel(), yy.ravel()])

# Reshape output to match grid shape
Z = Z.reshape(xx.shape)

# Plot decision regions
plt.contourf(xx, yy, Z, alpha=0.4)

# Plot actual data points
plt.scatter(X[:, 0], X[:, 1], c=y)

# Axis labels
plt.xlabel("Sepal Length")
plt.ylabel("Petal Length")

# Graph title
plt.title("Perceptron Decision Regions")

# Display graph
plt.show()


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a Perceptron Neural Network
# using the Iris flower dataset.
#
# The perceptron is trained to classify:
# 1. Setosa flower
# 2. Other flower classes
#
# Steps performed:
# 1. Load Iris dataset
# 2. Select two features for visualization
# 3. Train perceptron using weight updates
# 4. Create decision boundary
# 5. Plot classification regions and data points
#
# NumPy is used for calculations,
# Matplotlib for plotting graphs,
# and Scikit-learn for dataset loading.
# ---------------------------------------------------------