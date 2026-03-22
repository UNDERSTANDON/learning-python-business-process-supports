# Learning Python for Business Process Supports

## Description

This project demonstrates a complete data science workflow for analyzing sales data of mobiles and laptops. It covers data cleaning, exploratory data analysis (EDA), machine learning model training, and model evaluation using Python.

The project uses a dataset containing sales information for mobiles and laptops, which is processed through various stages to extract insights and build predictive models.

## Installation

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd learning-python-business-process-supports
   ```

2. **Set up a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required packages:**
   ```bash
   pip install pandas numpy matplotlib kaggle kagglehub
   ```

4. **Download the dataset:**
   - Download `mobiles-and-laptop-sales-data.zip` from Kaggle or the provided source.
   - Extract the contents to the project directory.

## Usage

Run the scripts in the following sequence:

1. **app.py** - Main application entry point
2. **clean_up_dataset.py** - Data cleaning and preprocessing
3. **eda.py** - Exploratory Data Analysis
4. **ml_training.py** - Machine learning model training
5. **model_evaluation.py** - Model evaluation and results

Execute each script using:
```bash
python script_name.py
```

## Project Structure

- `app.py` - Main application script
- `clean_up_dataset.py` - Data cleaning utilities
- `eda.py` - Exploratory data analysis
- `ml_training.py` - Machine learning training pipeline
- `model_evaluation.py` - Model performance evaluation
- `launch.json` - VS Code launch configuration
- `README.md` - Project documentation

## Requirements

- Python 3.7+
- pandas
- numpy
- matplotlib
- kaggle
- kagglehub

## License

This project is for educational purposes. Please check the dataset license for usage restrictions.
