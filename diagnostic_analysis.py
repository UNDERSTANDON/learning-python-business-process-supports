import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import numpy as np

# Load the dataset
df = pd.read_csv('cleaned_mobile_sales_data.csv')

# Convert RAM and ROM to numerical (GB)
def to_gb(value):
    if 'TB' in str(value):
        return float(str(value).replace('TB', '')) * 1024
    else:
        return float(str(value).replace('GB', ''))

df['RAM_GB'] = df['RAM'].apply(to_gb)
df['ROM_GB'] = df['ROM'].apply(to_gb)

# Select the features used in the model
feature_cols = ['RAM_GB', 'ROM_GB', 'Price'] + [col for col in df.columns if col.startswith('Region_') or col.startswith('Brand_')]
X = df[feature_cols]
y = df['Quantity Sold']

print("=" * 60)
print("DIAGNOSTIC ANALYSIS: Why is Model Performance Low?")
print("=" * 60)

# 1. Check correlation of each feature with target
print("\n1. FEATURE-TARGET CORRELATION (Key Predictor Power):")
print("-" * 60)
correlations_with_target = {}
for col in ['RAM_GB', 'ROM_GB', 'Price']:
    corr = df[col].corr(df['Quantity Sold'])
    correlations_with_target[col] = corr
    print(f"   {col:15} vs Quantity Sold: {corr:7.4f}")

# 2. Load the trained model and check feature importance
print("\n2. FEATURE IMPORTANCE FROM RANDOM FOREST MODEL:")
print("-" * 60)
try:
    with open('sales_forecast_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    importances = model.feature_importances_
    feature_importance_dict = dict(zip(feature_cols, importances))
    
    # Sort by importance
    sorted_features = sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)
    
    print("   Top 10 Most Important Features:")
    for i, (feature, importance) in enumerate(sorted_features[:10], 1):
        print(f"   {i:2}. {feature:30} : {importance:.4f}")
    
    # Check if top features are the ones we think matter
    top_3_importance_sum = sum([imp for _, imp in sorted_features[:3]])
    print(f"\n   Top 3 features account for {top_3_importance_sum*100:.1f}% of importance")
    
except Exception as e:
    print(f"   Could not load model: {e}")

# 3. Data distribution analysis
print("\n3. TARGET VARIABLE DISTRIBUTION:")
print("-" * 60)
print(f"   Mean Quantity Sold: {y.mean():.2f}")
print(f"   Std Dev: {y.std():.2f}")
print(f"   Min: {y.min()}, Max: {y.max()}")
print(f"   Unique values: {y.nunique()}")

# 4. Feature variance
print("\n4. FEATURE VARIANCE (Predictive Signal Strength):")
print("-" * 60)
for col in ['RAM_GB', 'ROM_GB', 'Price']:
    variance = df[col].var()
    print(f"   {col:15} variance: {variance:.2f}")

print("\n" + "=" * 60)
print("INTERPRETATION:")
print("=" * 60)
print("""
If correlations with Quantity Sold are LOW (< 0.3):
    → Features have weak predictive power
    → Likely issue: Synthetic data OR quantity is independent of specs

If feature importance is BALANCED across many features:
    → Model struggles to find clear patterns
    → Likely issue: Too much noise, weak relationships

If target has LOW variance or LIMITED unique values:
    → Hard to predict (little variation to explain)
    → Issue: Limited information in the target variable
""")
