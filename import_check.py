# Install dependencies as needed:
# pip install kagglehub[pandas-datasets]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import kagglehub
from kagglehub import KaggleDatasetAdapter

# Set the path to the file you'd like to load (from the dataset's files).
# For "vinothkannaece/mobiles-and-laptop-sales-data" the main file is:
file_path = "mobile_sales_data.csv"

# Load the latest version
try:
     df = kagglehub.dataset_load(
          KaggleDatasetAdapter.PANDAS,
          "vinothkannaece/mobiles-and-laptop-sales-data",
          file_path,
          # Provide any additional arguments like 
          # sql_query or pandas_kwargs. See the 
          # documentation for more information:     # https://github.com/Kaggle/kagglehub/blob/main/README.md#kaggledatasetadapterpandas
     )
except Exception as e:
     print(f"Error loading dataset 'vinothkannaece/mobiles-and-laptop-sales-data' from file '{file_path}': {e}")
     raise

print("Dataset loaded successfully. Here's a preview:")
print(df.head())


