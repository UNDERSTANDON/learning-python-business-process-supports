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
   pip install -r requirements_modules.txt
   ```

4. **Dataset:**
   - The dataset `mobiles-and-laptop-sales-data.zip` is included in the repository.
   - Extract the contents to the project directory.

## Usage

Run the scripts in the following sequence:

1. **import_check.py** - Check if all of the modules are working correctly
2. **clean_up_dataset.py** - Data cleaning and preprocessing
3. **eda.py** - Exploratory Data Analysis
4. **ml_training.py** - Machine learning model training
5. **model_evaluation.py** - Model evaluation and results

Execute each script using:
```bash
python script_name.py
```

## Project Structure

- `import_check.py` - Importation check
- `clean_up_dataset.py` - Data cleaning utilities
- `eda.py` - Exploratory data analysis
- `import_check.py` - Module import verification
- `ml_training.py` - Machine learning training pipeline
- `model_evaluation.py` - Model performance evaluation
- `launch.json` - VS Code launch configuration
- `requirements_modules.txt` - List of required Python packages
- `mobiles-and-laptop-sales-data.zip` - Dataset archive
- `README.md` - Project documentation

## Requirements

- Python 3.7+
- See `requirements_modules.txt` for the list of required packages:
  - numpy
  - pandas
  - matplotlib
  - scikit-learn
  - tensorflow
  - kaggle
  - kagglehub
  - seaborn
  - sklearn
  - pickle

## License

This project is for educational purposes. Please check the dataset license for usage restrictions.
