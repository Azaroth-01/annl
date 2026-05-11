import numpy as np

# Function for checking threshold value
def linear_threshold_gate(dot, T):

    # Returns binary output
    # If dot product >= threshold → 1
    # Else → 0
    if dot >= T:
        return 1
    else:
        return 0
    

# Matrix of inputs
input_table = np.array([

    [0,0], # both inputs are 0

    [0,1], # first input 0, second input 1

    [1,0], # first input 1, second input 0

    [1,1]  # both inputs are 1
])

# Print input table
print(f"Input Table:\n{input_table}")

# Define weights
weights = np.array([1, -1])

# Calculate dot products
# @ operator performs matrix multiplication
dot_products = input_table @ weights

# Threshold value
T = 1

# Check activation for each input row
for i in range(0,4):

    # Apply threshold gate
    activation = linear_threshold_gate(dot_products[i], T)

    # Print activation output
    print(f'Activation: {activation}')


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a Linear Threshold Gate.
#
# The program:
# 1. Takes binary input combinations
# 2. Multiplies inputs with weights
# 3. Calculates dot product
# 4. Compares result with threshold value
# 5. Produces binary output (0 or 1)
#
# If dot product >= threshold:
# Output = 1
#
# Else:
# Output = 0
#
# NumPy is used for matrix and vector operations.
# ---------------------------------------------------------