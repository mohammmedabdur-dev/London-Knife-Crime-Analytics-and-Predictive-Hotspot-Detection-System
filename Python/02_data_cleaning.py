from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 21, globals())

# Remove exact duplicate rows from clean_df
clean_df = clean_df.drop_duplicates()

print("Original rows:", len(raw_df))
print("Rows after removing duplicates:", len(clean_df))
print("Duplicates remaining:", clean_df.duplicated().sum())

# Convert Month_Year to datetime
clean_df['Month_Year'] = pd.to_datetime(clean_df['Month_Year'])

print(clean_df['Month_Year'].dtype)
print(clean_df['Month_Year'].head())

# Clean missing and unknown geographical values

# Replace actual NaN values
clean_df['Borough_SNT'] = clean_df['Borough_SNT'].fillna('Unknown')
clean_df['Area Name'] = clean_df['Area Name'].fillna('Unknown')
clean_df['Area Code'] = clean_df['Area Code'].fillna('Unknown')

# Replace N/K and other "not known" values with Unknown
clean_df = clean_df.replace(
    to_replace=r'(?i)^N/K.*$',
    value='Unknown',
    regex=True
)

# Replace geography-not-known labels
clean_df['Area Type'] = clean_df['Area Type'].replace(
    {
        'Borough (Georgraphy Not Known)': 'Borough',
        'Safer Neighbourhood Teams (Geography Not Known)': 'Safer Neighbourhood Teams'
    }
)

# Replace invalid area code
clean_df['Area Code'] = clean_df['Area Code'].replace('-1', 'Unknown')

print("Missing Values after cleaning:")
print(clean_df.isnull().sum())

print("\nRemaining N/K values:")
print(
    clean_df.astype(str)
    .apply(lambda col: col.str.contains('N/K', case=False, na=False))
    .sum()
)

print("Shape:", clean_df.shape)

print("\nData Types:")
print(clean_df.dtypes)

print("\nMissing Values:")
print(clean_df.isnull().sum())

print("\nDuplicate Rows:")
print(clean_df.duplicated().sum())

print("Minimum Month:", clean_df['Month_Year'].min())
print("Maximum Month:", clean_df['Month_Year'].max())

# Display the first five rows to inspect the dataset structure.
clean_df.head()

print("Number of unique months:", clean_df['Month_Year'].nunique())

print("\nMonths:")
print(clean_df['Month_Year'].sort_values().unique())

print("Unique Borough/SNT:", clean_df['Borough_SNT'].nunique())
print("Unique Area Names:", clean_df['Area Name'].nunique())
print("Unique Area Codes:", clean_df['Area Code'].nunique())

print("Crime Types:")
print(clean_df['Crime Type'].value_counts())

print("\nCrime Subtypes:")
print(clean_df['Crime Subtype'].value_counts())

print("\nMeasures:")
print(clean_df['Measure'].value_counts())

print("\nFinancial Years:")
print(clean_df['Financial Year'].value_counts())