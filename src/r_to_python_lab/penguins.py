"Translating R code to Py"

import pandas as pd
import numpy as np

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

def summary_by_species(data, var):
    """Return a summary of the specified variable grouped by species"""
    data_grouped = data.groupby("species", observed = True)[var]
    n = data_grouped.count()
    mean = data_grouped.mean()
    sd = data_grouped.std()
    se = sd / np.sqrt(n)
    summary = pd.DataFrame({"n": n, "mean": mean, "sd": sd, "se": se})
    return summary.reset_index()

def zscore(arr):
    """Return the z-scores of the input array"""
    return (arr - np.mean(arr)) / np.std(arr, ddof=1)

def zscore_by_species(data, var):   
    """Return the z-scores of the specified variable grouped by species"""
    return data.groupby("species", observed = True)[var].transform(zscore)






