import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# Load your orders CSV
df = pd.read_csv('orders.csv')

# Create a target column: Total Sales
df['Total_Sales'] = df['Quantity'] * df['Price']

# Use Quantity as input (X) and Total_Sales as output (y)
X = df[['Quantity']]
y = df['Total_Sales']

print(df[['Quantity', 'Price', 'Total_Sales']].head())
# Split data into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
# Make predictions on test data
y_pred = model.predict(X_test)
# Evaluate the model
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))
# Predict total sales for a new order with 7 items
new_quantity = pd.DataFrame({'Quantity': [7]})  # DataFrame with same column name
predicted_sales = model.predict(new_quantity)
print(f"Predicted Total Sales for {new_quantity['Quantity'][0]} items = ${predicted_sales[0]:.2f}")
#Visualize Quantity vs Total Sales
plt.scatter(X, y, color='blue', label='Actual Total Sales')
plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
plt.xlabel('Quantity')
plt.ylabel('Total Sales')
plt.title('Quantity vs Total Sales Prediction')
plt.legend()
plt.show()
