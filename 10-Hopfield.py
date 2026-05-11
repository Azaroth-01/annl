import numpy as np

# Define 4 bipolar patterns
# Bipolar values use:
# 1 and -1

patterns = np.array([

    [1, -1, 1, -1],

    [-1, 1, -1, 1],

    [1, 1, -1, -1],

    [-1, -1, 1, 1]
])

# Number of neurons
# shape[1] gives number of columns
n = patterns.shape[1]

# Initialize weight matrix with zeros
W = np.zeros((n, n))

# Train Hopfield Network
for p in patterns:

    # Outer product stores pattern associations
    W += np.outer(p, p)

# Remove self-connections
# Diagonal elements become 0
np.fill_diagonal(W, 0)

# Display weight matrix
print("Weight Matrix:")

print(W)

# Test pattern (noisy input)
test_pattern = np.array([1, -1, 1, 1])

print("\nTest Pattern:")

print(test_pattern)

# Recall process

# Multiply weight matrix with test pattern
# sign() converts values into:
# positive → 1
# negative → -1
recalled = np.sign(np.dot(W, test_pattern))

# Display recalled pattern
print("\nRecalled Pattern:")

print(recalled)


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a Hopfield Network.
#
# Hopfield Network is a recurrent neural network
# used for associative memory and pattern recall.
#
# Steps performed:
# 1. Define bipolar training patterns
# 2. Initialize weight matrix
# 3. Train network using outer product rule
# 4. Remove self-connections
# 5. Give noisy test pattern
# 6. Recall stored pattern using weight matrix
# 7. Display recalled output
#
# The network stores patterns and
# recalls the closest matching pattern.
#
# NumPy is used for matrix and vector operations.
# ---------------------------------------------------------