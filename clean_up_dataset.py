import pandas as pd

# Load the dataset
df = pd.read_csv('mobile_sales_data.csv')

# Step 1: Clean up data

# Missing Value Imputation
# For SSD, impute 'Not Applicable' for mobile devices
df.loc[df['Product'] == 'Mobile Phone', 'SSD'] = df.loc[df['Product'] == 'Mobile Phone', 'SSD'].fillna('Not Applicable')

# Handle other missing values if any (though from sample, SSD is the main one mentioned)
# For simplicity, fill other NaNs with 'Unknown' or appropriate values, but based on plan, focus on SSD

# Feature Engineering
# Convert Inward Date and Dispatch Date to datetime
df['Inward Date'] = pd.to_datetime(df['Inward Date'])
df['Dispatch Date'] = pd.to_datetime(df['Dispatch Date'])

# Calculate Processing Time as the difference in days
df['Processing Time'] = (df['Dispatch Date'] - df['Inward Date']).dt.days

# Categorical Encoding
# Apply One-Hot Encoding to Region and Brand
df = pd.get_dummies(df, columns=['Region', 'Brand'], prefix=['Region', 'Brand'])

# Save the cleaned dataset
df.to_csv('cleaned_mobile_sales_data.csv', index=False)

print("Data cleaning completed. Cleaned dataset saved as 'cleaned_mobile_sales_data.csv'")