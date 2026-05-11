import numpy as np

# Sigmoid activation function
# Output range: 0 to 1
def sigmoid(x):

    return 1 / (1 + np.exp(-x))

# Derivative of sigmoid function
# Used during backpropagation
def sigmoid_derivative(x):

    return x * (1 - x)

# Input dataset
X = np.array([

    [0, 0],

    [0, 1],

    [1, 0],

    [1, 1]
])

# Output dataset
y = np.array([

    [0],

    [1],

    [1],

    [0]
])

# Set random seed
# Gives same random values every run
np.random.seed(1)

# Network architecture

# Number of input neurons
input_neurons = 2

# Number of hidden neurons
hidden_neurons = 4

# Number of output neurons
output_neurons = 1

# Initialize weights and biases randomly

# Input layer → Hidden layer weights
W1 = np.random.uniform(
    size=(input_neurons, hidden_neurons)
)

# Hidden layer bias
B1 = np.random.uniform(
    size=(1, hidden_neurons)
)

# Hidden layer → Output layer weights
W2 = np.random.uniform(
    size=(hidden_neurons, output_neurons)
)

# Output layer bias
B2 = np.random.uniform(
    size=(1, output_neurons)
)

# Training parameters
learning_rate = 0.1
epochs = 5000

# Training process
for epoch in range(epochs):

    # -------------------------------------------------
    # Feed Forward Process
    # -------------------------------------------------

    # Weighted sum at hidden layer
    hidden_input = np.dot(X, W1) + B1

    # Apply activation function
    hidden_output = sigmoid(hidden_input)

    # Weighted sum at output layer
    final_input = np.dot(hidden_output, W2) + B2

    # Final predicted output
    predicted_output = sigmoid(final_input)

    # -------------------------------------------------
    # Error Calculation
    # -------------------------------------------------

    # Difference between actual and predicted output
    error = y - predicted_output

    # -------------------------------------------------
    # Back Propagation
    # -------------------------------------------------

    # Calculate gradient for output layer
    d_output = error * sigmoid_derivative(predicted_output)

    # Calculate hidden layer error
    error_hidden = d_output.dot(W2.T)

    # Calculate gradient for hidden layer
    d_hidden = error_hidden * sigmoid_derivative(hidden_output)

    # -------------------------------------------------
    # Update Weights and Biases
    # -------------------------------------------------

    # Update hidden → output weights
    W2 += hidden_output.T.dot(d_output) * learning_rate

    # Update output bias
    B2 += np.sum(
        d_output,
        axis=0,
        keepdims=True
    ) * learning_rate

    # Update input → hidden weights
    W1 += X.T.dot(d_hidden) * learning_rate

    # Update hidden bias
    B1 += np.sum(
        d_hidden,
        axis=0,
        keepdims=True
    ) * learning_rate

    # Print error every 1000 epochs
    if epoch % 1000 == 0:

        print(
            "Error at epoch",
            epoch,
            ":",
            np.mean(np.abs(error))
        )

# Display final output
print("\nPredicted Output:")

print(predicted_output)


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a
# Back Propagation Feed Forward Neural Network.
#
# The network is trained using XOR data.
#
# Steps performed:
# 1. Define input and output datasets
# 2. Initialize weights and biases randomly
# 3. Perform feed forward computation
# 4. Calculate prediction error
# 5. Perform backpropagation
# 6. Update weights and biases
# 7. Repeat training for multiple epochs
# 8. Display final predicted outputs
#
# The network contains:
# - Input layer
# - Hidden layer
# - Output layer
#
# Sigmoid activation function is used
# for nonlinear learning.
#
# NumPy is used for matrix operations
# and neural network calculations.
# ---------------------------------------------------------