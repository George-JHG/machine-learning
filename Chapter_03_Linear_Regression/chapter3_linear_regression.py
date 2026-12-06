import random
import numpy as np
import matplotlib.pyplot as plt

def square_trick(base_price, price_per_room, num_rooms, price, learning_rate):
    predicted_price = base_price + price_per_room * num_rooms
    base_price += learning_rate * (price - predicted_price)
    price_per_room += learning_rate * num_rooms * (price - predicted_price)
    return price_per_room, base_price

# RMSE calculation function from the book
def rmse(labels, predictions):
    n = len(labels)
    differences = np.subtract(labels, predictions)
    return np.sqrt(1.0 / n * (np.dot(differences, differences)))

def linear_regression_with_rmse(features, labels, learning_rate=0.01, epochs=10000):
    price_per_room = random.random()
    base_price = random.random()
    
    # 1. Create an empty list to record the RMSE error after each iteration
    errors = []
    
    for epoch in range(epochs):
        # 2. Calculate predicted prices for all houses using the current slope and intercept
        predictions = base_price + price_per_room * features
        # 3. Compute the current RMSE and append it to the errors list
        errors.append(rmse(labels, predictions))
        
        # 4. Pick a random house and update the weights (same as before)
        i = random.randint(0, len(features) - 1)
        num_rooms = features[i]
        price = labels[i]
        price_per_room, base_price = square_trick(
            base_price, price_per_room, num_rooms, price, learning_rate
        )
        
    return price_per_room, base_price, errors

# Prepare the dataset
features = np.array([1, 2, 3, 5, 6, 7])
labels = np.array([155, 197, 244, 356, 407, 448])

# Run training to get the final parameters and the error history over 10,000 epochs
price_per_room, base_price, errors = linear_regression_with_rmse(
    features, labels, learning_rate=0.01, epochs=10000
)

# Plot the error curve (corresponds to Figure 3.23 in the book)
plt.plot(errors) # For scatter dots like the book, use: plt.scatter(range(len(errors)), errors)
plt.xlabel("Epochs (Iterations)")
plt.ylabel("RMSE Error")
plt.title("Error Function over Epochs")
plt.show()