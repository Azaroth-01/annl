import numpy as np

# Define the Perceptron class
class Perceptron:

    # Constructor to initialize weights and learning rate
    def __init__(self, input_size, lr=0.1):

        # Initialize weights with zeros
        # +1 for bias weight
        self.W = np.zeros(input_size + 1)

        # Learning rate
        self.lr = lr

    # Activation function
    # Returns 1 if value >= 0 else 0
    def activation_fn(self, x):
        return 1 if x >= 0 else 0

    # Prediction function
    def predict(self, x):

        # Insert bias input as 1
        x = np.insert(x, 0, 1)

        # Calculate weighted sum
        z = self.W.T.dot(x)

        # Apply activation function
        a = self.activation_fn(z)

        return a

    # Training function
    def train(self, X, Y, epochs):

        # Repeat training for given epochs
        for _ in range(epochs):

            # Traverse all training samples
            for i in range(Y.shape[0]):

                x = X[i]

                # Predict output
                y = self.predict(x)

                # Calculate error
                e = Y[i] - y

                # Update weights
                self.W = self.W + self.lr * e * np.insert(x, 0, 1)


# Define the input data
# Binary representation of digits 0 to 9
X = np.array([

    [0,0,0,0,0,0,1,0,0,0],  # 0

    [0,0,0,0,0,0,1,0,0,1],  # 1

    [0,0,0,0,0,0,1,0,1,0],  # 2

    [0,0,0,0,0,0,1,0,1,1],  # 3

    [0,0,0,0,0,1,1,0,0,0],  # 4

    [0,0,0,0,0,1,0,1,0,1],  # 5

    [0,0,0,0,0,1,1,1,0,0],  # 6

    [0,0,0,0,0,1,1,1,1,0],  # 7

    [0,0,0,0,0,1,0,1,1,0],  # 8

    [0,0,0,0,0,0,1,1,1,0],  # 9
])

# Output labels
# 0 = Even
# 1 = Odd
Y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

# Create Perceptron object
perceptron = Perceptron(input_size=10)

# Train the perceptron
perceptron.train(X, Y, epochs=100)

# Test dataset
test_X = np.array([

    [0,0,0,0,0,0,1,0,0,0],  # 0

    [0,0,0,0,0,0,1,0,0,1],  # 1

    [0,0,0,0,0,0,1,0,1,0],  # 2

    [0,0,0,0,0,0,1,0,1,1],  # 3

    [0,0,0,0,0,1,1,0,0,0],  # 4

    [0,0,0,0,0,1,0,1,0,1],  # 5

    [0,0,0,0,0,1,1,1,0,0],  # 6

    [0,0,0,0,0,1,1,1,1,0],  # 7

    [0,0,0,0,0,1,0,1,1,0],  # 8

    [0,0,0,0,0,0,1,1,1,0],  # 9
])

# Test the perceptron
for i in range(test_X.shape[0]):

    x = test_X[i]

    # Predict whether number is even or odd
    y = perceptron.predict(x)

    print(f'{x} is {"even" if y == 0 else "odd"}')


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a Perceptron Neural Network.
#
# The perceptron is trained to classify numbers
# as EVEN or ODD using binary input patterns.
#
# Steps performed:
# 1. Initialize weights and learning rate
# 2. Calculate weighted sum
# 3. Apply activation function
# 4. Update weights using error correction
# 5. Train for multiple epochs
# 6. Predict whether input number is even or odd
#
# NumPy is used for vector and matrix operations.
# ---------------------------------------------------------