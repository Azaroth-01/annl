import numpy as np                     # Library for mathematical operations
import matplotlib.pyplot as plt        # Library for plotting graphs

# Sigmoid Activation Function
# Formula: 1 / (1 + e^-x)
# Output range: 0 to 1
def sigmoid(x):
    return 1/(1+np.exp(-x))

# ReLU Activation Function
# Returns 0 for negative values
# Returns same value for positive values
def relu(x):
    return np.maximum(0,x)

# Tanh Activation Function
# Output range: -1 to 1
def tanh(x):
    return np.tanh(x)

# Softmax Activation Function
# Converts values into probabilities
# Sum of outputs becomes 1
def softmax(x):
    return np.exp(x) / np.sum(np.exp(x))

# Create x values from -10 to 10
# 100 equally spaced values
x = np.linspace(-10, 10, 100)

# Create 2x2 subplot layout
# figsize defines graph window size
fig, axs = plt.subplots(2,2,figsize = (8,8))

# Plot Sigmoid graph
axs[0,0].plot(x,sigmoid(x))
axs[0,0].set_title('Sigmoid')

# Plot ReLU graph
axs[0,1].plot(x, relu(x))
axs[0,1].set_title('ReLu')

# Plot Tanh graph
axs[1,0].plot(x, tanh(x))
axs[1,0].set_title('Tanh')

# Plot Softmax graph
axs[1,1].plot(x, softmax(x))
axs[1,1].set_title('Softmax')

# Add common title for all graphs
fig.suptitle('Common Activation Functions')

# Add x-axis and y-axis labels to all graphs
for ax in axs.flat:
    ax.set(xlabel='x', ylabel='y')
    
# Adjust spacing between graphs
# wspace = width spacing
# hspace = height spacing
plt.subplots_adjust(
    left=0.1,
    bottom=0.1,
    right=0.9,
    top=0.9,
    wspace=0.4,
    hspace=0.4
)

# Display all graphs
plt.show()

# ---------------------------------------------------------
# Explanation:
# This program demonstrates different activation functions
# used in Artificial Neural Networks.
#
# It creates graphs for:
# 1. Sigmoid
# 2. ReLU
# 3. Tanh
# 4. Softmax
#
# The graphs help visualize how each activation function
# transforms input values into output values.
#
# Matplotlib is used for plotting and NumPy is used for
# mathematical calculations.
# ---------------------------------------------------------