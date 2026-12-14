import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
X = np.array([
    [0, 0],
    [1, 0],
    [0, 1],
    [1, 1]
])

y = np.array([1, 3, 4, 7])

# Train model
model = LinearRegression()
model.fit(X, y)

# Print coefficients
print("w0:", model.intercept_)
print("w1:", model.coef_[0])
print("w2:", model.coef_[1])

# Create meshgrid for regression plane
x1_range = np.linspace(0, 1, 10)
x2_range = np.linspace(0, 1, 10)

x1_grid, x2_grid = np.meshgrid(x1_range, x2_range)

# Predict Z values (y) for the plane
y_grid = (model.intercept_
          + model.coef_[0] * x1_grid
          + model.coef_[1] * x2_grid)

# Create 3D plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

# Plot actual data points
ax.scatter(X[:, 0], X[:, 1], y,
           color='red', s=80, label='Actual Points')

# Plot regression plane
ax.plot_surface(x1_grid, x2_grid, y_grid,
                alpha=0.5, color='blue')

# Labels and title
ax.set_xlabel('X1')
ax.set_ylabel('X2')
ax.set_zlabel('Y')
ax.set_title('Multiple Linear Regression - 3D Plot')

ax.legend()
plt.show()
