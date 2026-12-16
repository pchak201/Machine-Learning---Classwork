#implement multiple linear regression with gradient descent for 3 iterations and plot each iteration

import numpy as np
import matplotlib.pyplot as plt

# Training data
x = np.array([1, 2, 3, 4])
y = np.array([3, 4, 6, 7])

# Initial weights
w0 = 0
w1 = 0

alpha = 0.1
iterations = 10 
n = len(x)

# Plot original data points
plt.scatter(x, y, color='red', label='Actual data')

for i in range(iterations):

    # Predictions
    y_pred = w0 + w1 * x

    # Calculate gradients
    dw0 = (1/n) * np.sum(y_pred - y)
    dw1 = (1/n) * np.sum((y_pred - y) * x)

    # Update weights
    w0 = w0 - alpha * dw0
    w1 = w1 - alpha * dw1

    # Plot regression line after each iteration
    plt.plot(x, w0 + w1*x, label=f'Iteration {i+1}')

    print(f"Iteration {i+1}: w0={w0:.4f}, w1={w1:.4f}")

plt.xlabel('X')
plt.ylabel('Y')
plt.title('Linear Regression using Gradient Descent')
plt.legend()
plt.grid()
plt.show()