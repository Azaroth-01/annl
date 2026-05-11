import numpy as np

# Define Neural Network class
class NeuralNetwork:

    # Constructor
    def __init__(self, input_size, hidden_size, output_size):

        # Initialize weights for input → hidden layer
        self.W1 = np.random.randn(input_size, hidden_size)

        # Initialize bias for hidden layer
        self.b1 = np.zeros((1, hidden_size))

        # Initialize weights for hidden → output layer
        self.W2 = np.random.randn(hidden_size, output_size)

        # Initialize bias for output layer
        self.b2 = np.zeros((1, output_size))

    # Sigmoid activation function
    def sigmoid(self, x):

        # Output range: 0 to 1
        return 1 / (1 + np.exp(-x))

    # Derivative of sigmoid function
    def sigmoid_derivative(self, x):

        return x * (1 - x)

    # Forward propagation
    def forward_propagation(self, X):

        # z1 = weighted sum at hidden layer
        self.z1 = np.dot(X, self.W1) + self.b1

        # Apply activation function
        self.a1 = self.sigmoid(self.z1)

        # z2 = weighted sum at output layer
        self.z2 = np.dot(self.a1, self.W2) + self.b2

        # Final predicted output
        self.y_hat = self.sigmoid(self.z2)

        return self.y_hat

    # Backward propagation
    def backward_propagation(self, X, y, y_hat):

        # Calculate prediction error
        self.error = y - y_hat

        # Error signal for output layer
        self.delta2 = self.error * self.sigmoid_derivative(y_hat)

        # Propagate error to hidden layer
        self.a1_error = self.delta2.dot(self.W2.T)

        # Error signal for hidden layer
        self.delta1 = self.a1_error * self.sigmoid_derivative(self.a1)

        # Update weights and biases
        self.W2 += self.a1.T.dot(self.delta2)

        self.b2 += np.sum(self.delta2, axis=0, keepdims=True)

        self.W1 += X.T.dot(self.delta1)

        self.b1 += np.sum(self.delta1, axis=0)

    # Training function
    def train(self, X, y, epochs, learning_rate):

        # Repeat training for given epochs
        for i in range(epochs):

            # Perform forward propagation
            y_hat = self.forward_propagation(X)

            # Perform backward propagation
            self.backward_propagation(X, y, y_hat)

            # Print error every 100 epochs
            if i % 100 == 0:
                print("Error at epoch", i, ":", np.mean(np.abs(self.error)))

    # Prediction function
    def predict(self, X):

        return self.forward_propagation(X)


# Define XOR input dataset
X = np.array([

    [0, 0],

    [0, 1],

    [1, 0],

    [1, 1]
])

# Define XOR output dataset
y = np.array([

    [0],

    [1],

    [1],

    [0]
])

# Create neural network with:
# 2 input neurons
# 4 hidden neurons
# 1 output neuron
nn = NeuralNetwork(2, 4, 1)

# Train the neural network
nn.train(X, y, epochs=10000, learning_rate=0.1)

# Make predictions
predictions = nn.predict(X)

# Print predictions
print(predictions)


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a Feed Forward
# Backpropagation Neural Network.
#
# The network is trained using the XOR dataset.
#
# Steps performed:
# 1. Initialize weights and biases
# 2. Perform forward propagation
# 3. Calculate prediction error
# 4. Perform backward propagation
# 5. Update weights and biases
# 6. Repeat training for multiple epochs
# 7. Predict outputs after training
#
# The sigmoid activation function is used
# in hidden and output layers.
#
# NumPy is used for matrix operations
# and neural network calculations.
# ---------------------------------------------------------