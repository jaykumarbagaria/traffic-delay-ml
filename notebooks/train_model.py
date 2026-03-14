import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
df = pd.read_csv("data/traffic_dataset.csv")

# Features and target
X = df[["duration", "waiting_time"]]
y = df["delay"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Random Forest Model
# ---------------------------
rf = RandomForestRegressor()
rf.fit(X_train, y_train)

pred_rf = rf.predict(X_test)

mse_rf = mean_squared_error(y_test, pred_rf)
rmse_rf = np.sqrt(mse_rf)

print("Random Forest RMSE:", rmse_rf)

# ---------------------------
# Linear Regression Model
# ---------------------------
lr = LinearRegression()
lr.fit(X_train, y_train)

pred_lr = lr.predict(X_test)

mse_lr = mean_squared_error(y_test, pred_lr)
rmse_lr = np.sqrt(mse_lr)

print("Linear Regression RMSE:", rmse_lr)

# ---------------------------
# Feature Importance Plot
# ---------------------------
importance = rf.feature_importances_

features = X.columns

plt.bar(features, importance)
plt.title("Feature Importance for Traffic Delay Prediction")
plt.xlabel("Feature")
plt.ylabel("Importance")

plt.savefig("images/feature_importance.png")
plt.show()


# Delay distribution plot
plt.figure()
plt.hist(df["delay"], bins=30)
plt.title("Distribution of Vehicle Delay")
plt.xlabel("Delay (seconds)")
plt.ylabel("Number of Vehicles")

plt.savefig("images/delay_distribution.png")
plt.show()
