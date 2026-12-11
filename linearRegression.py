import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Dataset
x = np.array([-3.5,-2.5,-1.5,-0.5,0.5,1.5,2.5,3.5]).reshape(-1, 1)

y = np.array([346, 411, 392, 512, 626, 640, 611, 796])

# Create and train model
model = LinearRegression()
model.fit(x, y)

# Predict values
y_pred = model.predict(x)

# Print results
print("Slope:", model.coef_[0])
print("Intercept:", model.intercept_)

# Plot actual data
plt.scatter(x, y, color='blue', label='Actual Data')

# Plot regression line
plt.plot(x, y_pred, color='red', label='Regression Line')

# Labels and title
plt.xlabel("X Values")
plt.ylabel("Y Values")
plt.title("Linear Regression")

plt.legend()
plt.grid(True)
plt.show()
