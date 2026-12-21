from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display

from pathlib import Path
import sys
root = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "notebook_support.py").exists())
sys.path.insert(0, str(root))
from notebook_support import ROOT
# Import required libraries.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import os
os.chdir(ROOT)

from notebook_support import ROOT
source_path = ROOT / "Datasets/Raw_Dataset.csv"
if not source_path.is_file():
    raise FileNotFoundError(source_path)
df = pd.read_csv(source_path)
raw_df = df.copy()
clean_df = df.copy()

# Display the first five rows to inspect the dataset structure.
clean_df.head()

# Display the last five rows to inspect the end of the dataset.
clean_df.tail()

# Check the number of rows and columns.
clean_df.shape

clean_df.columns

clean_df.info()

clean_df.isnull().sum()

clean_df.duplicated().sum()

clean_df.describe()

print("Area Type:")
print(clean_df['Area Type'].unique())

print("\nCrime Type:")
print(clean_df['Crime Type'].unique())

print("\nCrime Subtype:")
print(clean_df['Crime Subtype'].unique())

print("\nMeasure:")
print(clean_df['Measure'].unique())

print("\nFinancial Year:")
print(clean_df['Financial Year'].unique())

clean_df[clean_df['Borough_SNT'].isnull() | 
   clean_df['Area Name'].isnull() | 
   clean_df['Area Code'].isnull()].head(10)

print("Missing Borough_SNT:")
print(clean_df['Borough_SNT'].isnull().sum())

print("\nMissing Area Name:")
print(clean_df['Area Name'].isnull().sum())

print("\nMissing Area Code:")
print(clean_df['Area Code'].isnull().sum())

print("\nArea Type for missing Borough_SNT:")
print(clean_df.loc[clean_df['Borough_SNT'].isnull(), 'Area Type'].value_counts())

print(clean_df['Area Code'].value_counts().head(10))

clean_df["Crime Subtype"].unique()

duplicates = clean_df[clean_df.duplicated(keep=False)]

print("Total duplicate rows:", len(duplicates))

duplicates.sort_values(
    by=['Month_Year', 'Area Name', 'Crime Subtype']
).head(20)