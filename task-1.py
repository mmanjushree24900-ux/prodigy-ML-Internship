from sklearn.linear_model import LinearRegression
import numpy as np

# Data (Area vs Price)
X = np.array([[500], [1000], [1500], [2000], [2500]])
y = np.array([100000, 200000, 300000, 400000, 500000])

model = LinearRegression()
model.fit(X, y)

predicted_price = model.predict([[1800]])
print("Task 1 is running successfully!")

print("Predicted House Price:", predicted_price[0])
