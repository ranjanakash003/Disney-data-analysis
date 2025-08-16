# %%
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
import networkx as nx
import numpy as np

# Load the dataset
df = pd.read_csv('disney_plus_titles.csv')

# --- Data Cleaning and Preprocessing ---

# Fill missing values
df['director'].fillna('Unknown', inplace=True)
df['cast'].fillna('Unknown', inplace=True)
df['country'].fillna('Unknown', inplace=True)

# Convert 'date_added' to datetime
df['date_added'] = pd.to_datetime(df['date_added'])

# Extract 'year_added'
df['year_added'] = df['date_added'].dt.year

print("Data has been loaded and cleaned successfully!")
df.info()