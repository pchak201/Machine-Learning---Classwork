#implement multiple linear regression using gradient descent

import numpy as np

# Training data
x = np.array([1, 2, 3, 4])
y = np.array([3, 4, 6, 7])

# Initial weights
w0 = 0
w1 = 0

# Learning rate
alpha = 0.1

# Number of iterations
iterations = 3

n = len(x)

for i in range(iterations):

    # Calculate predictions
    y_pred = w0 + w1 * x

    # Calculate gradients
    dw0 = (1/n) * np.sum(y_pred - y)
    dw1 = (1/n) * np.sum((y_pred - y) * x)

    # Update weights simultaneously
    w0 = w0 - alpha * dw0
    w1 = w1 - alpha * dw1

    print("Iteration:", i+1)
    print("w0 =", w0)
    print("w1 =", w1)
    print()
