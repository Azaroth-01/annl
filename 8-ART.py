import numpy as np

# ART1 Neural Network

class ART1:

    # Constructor
    def __init__(self, vigilance=0.6):

        # Vigilance parameter controls similarity matching
        self.vigilance = vigilance

        # Stores created categories
        self.categories = []

    # Training function
    def train(self, X):

        # Traverse each input pattern
        for pattern in X:

            matched = False

            # Compare pattern with existing categories
            for i, category in enumerate(self.categories):

                # Logical AND operation
                # Finds matching bits between pattern and category
                intersection = np.logical_and(
                    pattern,
                    category
                ).astype(int)

                # Calculate similarity measure
                match_value = np.sum(intersection) / np.sum(pattern)

                # Vigilance test
                # Checks whether similarity is sufficient
                if match_value >= self.vigilance:

                    # Update category with intersection values
                    self.categories[i] = intersection

                    print(
                        f"Pattern {pattern} belongs to Category {i+1}"
                    )

                    matched = True
                    break

            # If no matching category found
            # Create a new category
            if not matched:

                self.categories.append(pattern.copy())

                print(
                    f"Pattern {pattern} creates Category {len(self.categories)}"
                )


# Input patterns
X = np.array([

    [1, 1, 0, 0],

    [1, 1, 0, 1],

    [0, 0, 1, 1],

    [0, 1, 1, 1]
])

# Create ART1 Neural Network
# vigilance = similarity threshold
art = ART1(vigilance=0.6)

# Train the network
art.train(X)

# Display final categories
print("\nFinal Categories:")

for i, category in enumerate(art.categories):

    print(f"Category {i+1}: {category}")


# ---------------------------------------------------------
# Explanation:
# This program demonstrates an
# ART1 (Adaptive Resonance Theory) Neural Network.
#
# ART1 is used for pattern recognition
# and clustering of binary input patterns.
#
# Steps performed:
# 1. Define binary input patterns
# 2. Compare patterns with existing categories
# 3. Calculate similarity using vigilance test
# 4. Assign pattern to matching category
# 5. Create new category if no match found
# 6. Display final categories formed
#
# The vigilance parameter controls
# how similar patterns must be
# to belong to the same category.
#
# NumPy is used for vector and matrix operations.
# ---------------------------------------------------------