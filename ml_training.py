import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import pickle

# Load the cleaned dataset
df = pd.read_csv('cleaned_mobile_sales_data.csv')

# Convert RAM and ROM to numerical (GB) if not already
def to_gb(value):
     if 'TB' in str(value):
          return float(str(value).replace('TB', '')) * 1024
     else:
          return float(str(value).replace('GB', ''))

df['RAM_GB'] = df['RAM'].apply(to_gb)
df['ROM_GB'] = df['ROM'].apply(to_gb)

# Step 3: Machine Learning Training

# Select features: hardware specs and one-hot encoded regions/brands
feature_cols = ['RAM_GB', 'ROM_GB', 'Price'] + [col for col in df.columns if col.startswith('Region_') or col.startswith('Brand_')]
X = df[feature_cols]
y = df['Quantity Sold']

# Data Splitting: 80/20 train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {len(X_train)}")
print(f"Test set size: {len(X_test)}")

# Algorithm Selection: Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train the model
model.fit(X_train, y_train)

# Save the trained model using pickle
with open('sales_forecast_model.pkl', 'wb') as f:
     pickle.dump(model, f)

print("Model training completed. Trained model saved as 'sales_forecast_model.pkl'")