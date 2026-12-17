import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler
from ucimlrepo import fetch_ucirepo

# 1. Load & clean dataset
auto_mpg = fetch_ucirepo(id=9)
data = pd.concat([auto_mpg.data.features, auto_mpg.data.targets], axis=1)
data['horsepower'] = data['horsepower'].fillna(data['horsepower'].median())

# 2. Domain Feature Engineering
data['power_to_weight'] = data['horsepower'] / data['weight']
data['disp_per_cyl'] = data['displacement'] / data['cylinders']
data['weight_per_cyl'] = data['weight'] / data['cylinders']
data['car_age'] = 83 - data['model_year']
data = pd.get_dummies(data, columns=['origin'], drop_first=True)

features = data.drop(columns='mpg')
target = data['mpg']

# 3. Train/Test Split
x_train, x_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# 4. Linear Regression Model
linear_model = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    RobustScaler(),
    Ridge(alpha=5.0),
)
linear_model.fit(x_train, y_train)
y_test_pred = linear_model.predict(x_test)

print('--- Tuned Linear (Polynomial Ridge) Report ---')
print('MAE :', mean_absolute_error(y_test, y_test_pred))
print('RMSE:', np.sqrt(mean_squared_error(y_test, y_test_pred)))
print('R2  :', r2_score(y_test, y_test_pred))

# 5. Classification Report
bins = [0, 23, 100]
labels = ['Low_MPG', 'High_MPG']

y_test_class = pd.cut(y_test, bins=bins, labels=labels)
y_pred_class = pd.cut(y_test_pred, bins=bins, labels=labels)

print('\n--- Classification Report ---')
print(classification_report(y_test_class, y_pred_class))

# 6. Save trained model and feature names for frontend
joblib.dump(
    {
        'linear_model': linear_model,
        'feature_columns': features.columns.tolist(),
        'default_weight': float(features['weight'].median()),
    },
    'mpg_model.pkl',
)
print('\nModel saved successfully to mpg_model.pkl')