from azureml.core import Run
from azureml.core import Dataset, Workspace
import pandas as pd
import numpy as np
import argparse

from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error

import os
import joblib

run = Run.get_context()

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument('--l2_rate', type=float, dest='l2_rate', default=0.0)
args = parser.parse_args()
l2_rate = args.l2_rate
alpha = l2_rate
run.log('L2 Rate', l2_rate)

# ✅ FIXED: Get workspace from run context instead of config file
ws = run.experiment.workspace

# Load dataset
dt = Dataset.get_by_name(ws, "flightdelaydata")
df = dt.to_pandas_dataframe()

# Select features
df = df[['ArrDelay', 'DayofMonth', 'DayOfWeek', 'Month', 'OriginAirportID', 'DepDelay']]
df = df.dropna()
df = df[df['ArrDelay'] < 180]

X, y = df[['DayofMonth', 'DayOfWeek', 'Month', 'OriginAirportID', 'DepDelay']].values, df['ArrDelay'].values

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

# Train model
model = Ridge(alpha=alpha).fit(X_train, y_train)

# Make predictions
y_predict = model.predict(X_test)
r_squared = model.score(X_test, y_test)
mse = mean_squared_error(y_test, y_predict)

# Log metrics
run.log('r_squared', r_squared)
run.log('mean_squared_error', mse)

print(f"L2 Rate: {alpha}")
print(f"R²: {r_squared:.4f}")
print(f"MSE: {mse:.4f}")

# Save model
os.makedirs('outputs', exist_ok=True)
joblib.dump(value=model, filename='outputs/model.pkl')

run.complete()