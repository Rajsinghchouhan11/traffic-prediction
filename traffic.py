import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

data = pd.read_csv("traffic.csv")
print(data.head())
print(data.columns)
print(data.info())
print(data.describe())
print(data.isnull().sum())
data['date_time'] = pd.to_datetime(data['date_time'])
data['hour'] = data['date_time'].dt.hour
data['day'] = data['date_time'].dt.day
data['weekday'] = data['date_time'].dt.weekday
X = data[['hour','weekday','temperature']]  # features
y = data['traffic_volume']                  # target

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test
preds = model.predict(X_test)
print("MAE:", mean_absolute_error(y_test, preds))
from sklearn.metrics import r2_score
print("R2 Score:", r2_score(y_test, preds))
import matplotlib.pyplot as plt

plt.scatter(y_test, preds, alpha=0.5)
plt.xlabel("Actual Traffic Volume")
plt.ylabel("Predicted Traffic Volume")
plt.title("Actual vs Predicted Traffic")
plt.show()
import matplotlib.pyplot as plt
import numpy as np

importance = model.feature_importances_
for i, col in enumerate(X.columns):
    print(f"{col}: {importance[i]:.3f}")
    import joblib
joblib.dump(model, "traffic_model.pkl")
# Load the saved model
loaded_model = joblib.load("traffic_model.pkl")

# Try a sample prediction
sample = [[9, 2, 30]]   # hour=9AM, weekday=2 (Wednesday), temperature=30°C
print("Predicted Traffic (sample):", loaded_model.predict(sample))
weekday_map = {0:"Monday", 1:"Tuesday", 2:"Wednesday", 3:"Thursday", 4:"Friday", 5:"Saturday", 6:"Sunday"}
print("Weekday mapping:", weekday_map)
plt.barh(X.columns, importance)
plt.xlabel("Feature Importance")
plt.title("Which Features Affect Traffic the Most?")
plt.show()
results = pd.DataFrame({"Actual": y_test, "Predicted": preds})
results.to_csv("traffic_results.csv", index=False)
print("Results saved as traffic_results.csv")




