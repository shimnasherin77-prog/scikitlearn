import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

data = {
    'Hours_Studied':[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score':[35, 40, 50, 55, 60, 65, 70, 75, 85, 90]
}

df = pd.DataFrame(data)
print(df)

X = df[['Hours_Studied']]
y = df['Score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))


plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
plt.xlabel('Hours Studied')
plt.ylabel('Score')

plt.title('Study Hours vs Score Prediction')
plt.legend()

plt.show()

hours = 7.5
new_data = pd.DataFrame({'Hours_Studied': [hours]}) #DataFrame with same column name
predicted_score = model.predict(new_data)
print(f'Predicted Score for {hours} study hours= {predicted_score[0]:.2f}')
