import tensorflow as tf

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam

# Load MNIST handwritten digit dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# ---------------------------------------------------------
# Reduce dataset size for faster execution
# ---------------------------------------------------------

# Use only first 5000 training samples
X_train = X_train[:5000]
y_train = y_train[:5000]

# Use only first 1000 testing samples
X_test = X_test[:1000]
y_test = y_test[:1000]

# ---------------------------------------------------------
# Normalize pixel values
# Converts range from 0-255 to 0-1
# ---------------------------------------------------------

X_train = X_train / 255.0
X_test = X_test / 255.0

# ---------------------------------------------------------
# Define Neural Network Model
# ---------------------------------------------------------

model = Sequential([

    # Flatten layer converts:
    # 28x28 image → 784 input values
    Flatten(input_shape=(28, 28)),

    # Hidden Dense layer
    Dense(

        128,

        # ReLU activation function
        activation='relu'
    ),

    # Output layer
    # 10 neurons for digits 0-9
    Dense(

        10,

        # Softmax converts output into probabilities
        activation='softmax'
    )

])

# ---------------------------------------------------------
# Compile Model
# ---------------------------------------------------------

model.compile(

    # Adam optimizer updates weights
    optimizer=Adam(learning_rate=0.001),

    # Loss function for multi-class classification
    loss='sparse_categorical_crossentropy',

    # Performance metric
    metrics=['accuracy']
)

# ---------------------------------------------------------
# Train the Model
# ---------------------------------------------------------

model.fit(

    X_train,
    y_train,

    # Number of samples processed together
    batch_size=64,

    # Number of training iterations
    epochs=3,

    # Displays training progress
    verbose=1
)

# ---------------------------------------------------------
# Evaluate Model Performance
# ---------------------------------------------------------

loss, accuracy = model.evaluate(

    X_test,
    y_test
)

# ---------------------------------------------------------
# Display Results
# ---------------------------------------------------------

print(f"Test Loss: {loss}")

print(f"Test Accuracy: {accuracy}")


# ---------------------------------------------------------
# Explanation:
# This program demonstrates a simple
# Artificial Neural Network using TensorFlow.
#
# The MNIST dataset contains handwritten digits
# from 0 to 9.
#
# Steps performed:
# 1. Load MNIST dataset
# 2. Reduce dataset size for faster execution
# 3. Normalize image pixel values
# 4. Create neural network model
# 5. Compile the model
# 6. Train the model using backpropagation
# 7. Evaluate model accuracy
# 8. Display test loss and accuracy
#
# Layers used:
# - Flatten layer
# - Dense hidden layer
# - Dense output layer
#
# Activation functions:
# - ReLU
# - Softmax
#
# TensorFlow and Keras are used
# for deep learning implementation.
# ---------------------------------------------------------