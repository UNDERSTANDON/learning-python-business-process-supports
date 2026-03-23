import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned dataset
df = pd.read_csv('cleaned_mobile_sales_data.csv')

# Reconstruct Region column from one-hot encoding for plotting
region_cols = [col for col in df.columns if col.startswith('Region_')]
df['Region'] = df[region_cols].idxmax(axis=1).str.replace('Region_', '')

# Step 2: EDA

# Distribution Analysis: Plot Processing Time to identify outliers
# Since regions might correspond to warehouses, plot by region
plt.figure(figsize=(10, 6))
sns.boxplot(x='Region', y='Processing Time', data=df)
plt.title('Processing Time Distribution by Region')
plt.ylabel('Processing Time (days)')
plt.xticks(rotation=45)
plt.savefig('processing_time_by_region.png')
plt.show()

# Also, a histogram for overall Processing Time
plt.figure(figsize=(8, 6))
plt.hist(df['Processing Time'], bins=30, edgecolor='black')
plt.title('Distribution of Processing Time')
plt.xlabel('Processing Time (days)')
plt.ylabel('Frequency')
plt.savefig('processing_time_histogram.png')
plt.show()

# Datetime Period Heatmap
# Convert Dispatch Date to datetime
df['Dispatch Date'] = pd.to_datetime(df['Dispatch Date'])

# Extract datetime features
df['DayOfWeek'] = df['Dispatch Date'].dt.day_name()
df['Month'] = df['Dispatch Date'].dt.month

# Create a pivot table: Days of Week vs Month, with Quantity Sold as values
heatmap_data = df.pivot_table(values='Quantity Sold', index='DayOfWeek', columns='Month', aggfunc='sum')

# Reorder days of week (Monday to Sunday)
day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
heatmap_data = heatmap_data.reindex([day for day in day_order if day in heatmap_data.index])

# Generate heatmap
plt.figure(figsize=(12, 6))
sns.heatmap(heatmap_data, annot=True, cmap='YlGnBu', fmt='.0f', cbar_kws={'label': 'Total Quantity Sold'})
plt.title('Quantity Sold Heatmap: Day of Week vs Month')
plt.xlabel('Month')
plt.ylabel('Day of Week')
plt.tight_layout()
plt.savefig('datetime_heatmap.png')
plt.show()

print("EDA completed. Plots saved as 'processing_time_by_region.png', 'processing_time_histogram.png', and 'correlation_heatmap.png'")