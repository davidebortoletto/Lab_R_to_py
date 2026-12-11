"Translating R code to Py"

import pandas as pd

def load_penguins_data(path):
    """Load the dataset from a .csv file and returns a pd dataframe"""
    data = pd.read_csv(path)
    for col in data.columns:
        if pd.api.types.is_string_dtype(data[col]):      
            data[col] = data[col].astype("category")
    return data

def clean_data(data):
    """Clean the dataset by dropping rows with missing values"""
    return data.dropna()












