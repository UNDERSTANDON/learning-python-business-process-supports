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

# Correlation Mapping
# Convert RAM and ROM to numerical (GB)
def to_gb(value):
     if 'TB' in value:
          return float(value.replace('TB', '')) * 1024
     else:
          return float(value.replace('GB', ''))

df['RAM_GB'] = df['RAM'].apply(to_gb)
df['ROM_GB'] = df['ROM'].apply(to_gb)

# Select relevant columns for correlation
corr_cols = ['RAM_GB', 'ROM_GB', 'Price', 'Quantity Sold']
corr_matrix = df[corr_cols].corr()

# Generate heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap: Hardware Specs and Quantity Sold')
plt.savefig('correlation_heatmap.png')
plt.show()

print("EDA completed. Plots saved as 'processing_time_by_region.png', 'processing_time_histogram.png', and 'correlation_heatmap.png'")