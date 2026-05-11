import numpy as np

# Sigmoid activation function
# Output range: 0 to 1
def sigmoid(x):

    return 1 / (1 + np.exp(-x))

# Derivative of sigmoid function
# Used during backpropagation
def sigmoid_derivative(x):

    return x * (1 - x)

# XOR input dataset
X = np.array([

    [0, 0],

    [0, 1],

    [1, 0],

    [1, 1]
])

# XOR output dataset
y = np.array([

    [0],

    [1],

    [1],

    [0]
])

# Initialize random seed
# Ensures same random values every run
np.random.seed(1)

# Define number of neurons
input_neurons = 2
hidden_neurons = 2
output_neurons = 1

# Initialize weights and biases randomly

# Input layer → Hidden layer weights
W1 = np.random.uniform(size=(input_neurons, hidden_neurons))

# Hidden layer bias
B1 = np.random.uniform(size=(1, hidden_neurons))

# Hidden layer → Output layer weights
W2 = np.random.uniform(size=(hidden_neurons, output_neurons))

# Output layer bias
B2 = np.random.uniform(size=(1, output_neurons))

# Training parameters
epochs = 5000
lr = 0.1

# Training loop
for i in range(epochs):

    # -----------------------------
    # Forward Propagation
    # -----------------------------

    # Weighted sum at hidden layer
    hidden_input = np.dot(X, W1) + B1

    # Apply sigmoid activation
    hidden_output = sigmoid(hidden_input)

    # Weighted sum at output layer
    final_input = np.dot(hidden_output, W2) + B2

    # Final predicted output
    predicted_output = sigmoid(final_input)

    # -----------------------------
    # Error Calculation
    # -----------------------------

    # Difference between actual and predicted output
    error = y - predicted_output

    # -----------------------------
    # Backpropagation
    # -----------------------------

    # Calculate output layer gradient
    d_output = error * sigmoid_derivative(predicted_output)

    # Calculate hidden layer error
    error_hidden = d_output.dot(W2.T)

    # Calculate hidden layer gradient
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # -----------------------------
    # Update Weights and Biases
    # -----------------------------

    # Update output layer weights
    W2 += hidden_output.T.dot(d_output) * lr

    # Update output layer bias
    B2 += np.sum(d_output, axis=0, keepdims=True) * lr

    # Update hidden layer weights
    W1 += X.T.dot(d_hidden) * lr

    # Update hidden layer bias
    B1 += np.sum(d_hidden, axis=0, keepdims=True) * lr

# Display final predictions
print("Predicted Output:")
print(predicted_output)


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a Backpropagation
# Neural Network using the XOR problem.
#
# Steps performed:
# 1. Define XOR input and output dataset
# 2. Initialize weights and biases randomly
# 3. Perform forward propagation
# 4. Calculate prediction error
# 5. Perform backpropagation
# 6. Update weights and biases
# 7. Repeat training for multiple epochs
# 8. Display predicted outputs
#
# The network learns XOR logic using:
# - Hidden layer
# - Sigmoid activation function
# - Gradient-based weight updates
#
# NumPy is used for matrix calculations.
# ---------------------------------------------------------