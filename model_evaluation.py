import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np

# Load the cleaned dataset
df = pd.read_csv('cleaned_mobile_sales_data.csv')

# Convert RAM and ROM to numerical (GB)
def to_gb(value):
    if 'TB' in str(value):
        return float(str(value).replace('TB', '')) * 1024
    else:
        return float(str(value).replace('GB', ''))

df['RAM_GB'] = df['RAM'].apply(to_gb)
df['ROM_GB'] = df['ROM'].apply(to_gb)

# Select features
feature_cols = ['RAM_GB', 'ROM_GB', 'Price'] + [col for col in df.columns if col.startswith('Region_') or col.startswith('Brand_')]
X = df[feature_cols]
y = df['Quantity Sold']

# Data Splitting: 80/20 train-test split (same as training)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 4: Model Evaluation and Integration

# Load the trained model
try:
    with open('sales_forecast_model.pkl', 'rb') as f:
        model = pickle.load(f)
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    exit(1)

# Make predictions on test data
y_pred = model.predict(X_test)

# Performance Scoring
# Calculate R-squared
r2 = r2_score(y_test, y_pred)

# Calculate RMSE
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

# Display results
print(f"\n{'='*50}")
print(f"Model Performance Metrics")
print(f"{'='*50}")
print(f"R-squared (R²): {r2:.4f}")
print(f"Root Mean Square Error (RMSE): {rmse:.4f}")
print(f"{'='*50}\n")

# Save evaluation results to a file
with open('model_evaluation_results.txt', 'w') as f:
    f.write("Model Evaluation Results\n")
    f.write("=" * 50 + "\n")
    f.write(f"R-squared (R²): {r2:.4f}\n")
    f.write(f"Root Mean Square Error (RMSE): {rmse:.4f}\n")
    f.write("=" * 50 + "\n")
    f.write(f"\nTest Data Size: {len(X_test)}\n")
    f.write(f"Number of Features: {X_test.shape[1]}\n")

# Also save predictions for dashboarding
predictions_df = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred
})
predictions_df.to_csv('sales_predictions.csv', index=False)

print("Model evaluation completed.")
print("Results saved to 'model_evaluation_results.txt' and 'sales_predictions.csv'")