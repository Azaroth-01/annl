import numpy as np

# Define first pair of vectors
x1 = np.array([1, 1, 1, -1])
y1 = np.array([1, -1])

# Define second pair of vectors
x2 = np.array([-1, -1, 1, 1])
y2 = np.array([-1, 1])

# Compute weight matrix W
# np.outer() calculates outer product
# Weight matrix stores associations between vectors
W = np.outer(y1, x1) + np.outer(y2, x2)

# Define BAM function
def bam(x):

    # Multiply weight matrix with input vector
    y = np.dot(W, x)

    # Apply bipolar activation function
    # If value >= 0 → 1
    # Else → -1
    y = np.where(y >= 0, 1, -1)

    return y

# Test BAM with input vector
x_test = np.array([1, -1, -1, -1])

# Get output from BAM network
y_test = bam(x_test)

# Print input vector
print("Input x: ", x_test)

# Print output vector
print("Output y: ", y_test)


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a
# Bidirectional Associative Memory (BAM) Network.
#
# BAM is a type of recurrent neural network
# used to store and recall associated pattern pairs.
#
# Steps performed:
# 1. Define input-output vector pairs
# 2. Compute weight matrix using outer product
# 3. Store associations in BAM network
# 4. Test the network with an input vector
# 5. Recall the associated output vector
#
# The network uses bipolar values:
# 1 and -1
#
# NumPy is used for vector and matrix operations.
# ---------------------------------------------------------