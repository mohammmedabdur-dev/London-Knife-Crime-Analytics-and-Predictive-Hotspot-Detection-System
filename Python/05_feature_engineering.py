from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 110, globals())

# Import libraries for Sprint 2
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay, silhouette_score
from IPython.display import display
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib

SEED = 42

np.random.seed(SEED)

# Reuse the cleaned dataset from Sprint 1.
df = clean_df.copy()

# Ensure the date column is in datetime format.
df['Month_Year'] = pd.to_datetime(df['Month_Year'])

# Identify the columns required for predictive modelling.
required = {'Month_Year','Area Type','Borough_SNT','Crime Subtype','Measure','Count','Financial Year'}

assert required.issubset(df.columns)

assert df['Count'].notna().all() and df['Count'].ge(0).all()

print(df.shape, 'Duplicates:', df.duplicated().sum())

display(df.head(), df.isna().sum())

offences = df[df['Measure'].eq('Offences')].copy()

print('Sprint 1 offence rows:', len(offences))

print('Sprint 1 mixed-scope sum (not unique crimes):', offences.Count.sum())

display(offences.groupby(['Area Type','Crime Subtype']).Count.sum().unstack())

# Use only borough-level overall knife crime to avoid double counting.
base = offences[offences['Area Type'].eq('Borough') & offences['Crime Subtype'].eq('Knife Crime')].copy()

exclude = ['Unknown','Non MET police force','Aviation Security (SO18) (Legacy Only)']

base = base[~base.Borough_SNT.isin(exclude)]

# Aggregate offence counts for each borough and month.
panel = base.groupby(['Borough_SNT','Month_Year'], as_index=False).Count.sum().sort_values(['Borough_SNT','Month_Year'])

months = pd.date_range(panel.Month_Year.min(), panel.Month_Year.max(), freq='MS')

assert panel.Borough_SNT.nunique() == 32, 'Expected 32 London boroughs; inspect source coverage.'
assert panel.Month_Year.dt.is_month_start.all(), 'Expected month-start dates.'
assert len(months) >= 24, 'Insufficient history for lag features and holdout.'

expected = pd.MultiIndex.from_product([sorted(panel.Borough_SNT.unique()), months], names=['Borough_SNT','Month_Year'])
actual = pd.MultiIndex.from_frame(panel[['Borough_SNT','Month_Year']])
assert actual.is_unique and expected.difference(actual).empty and actual.difference(expected).empty, 'Missing or unexpected borough-month records; do not silently assume zero.'

city = panel.groupby('Month_Year').Count.sum()

print('Model scope:', len(panel), 'borough-months;', len(months), 'months;', panel.Count.sum(), 'recorded offences')

display(panel.head())

city.plot(figsize=(12,4), marker='o', title='Monthly recorded knife crime across 32 boroughs')
plt.ylabel('Offences')
plt.tight_layout()
plt.show()

panel.groupby('Borough_SNT').Count.sum().nlargest(10).sort_values().plot.barh(title='Historical top 10 boroughs')
plt.xlabel('Recorded offences')
plt.tight_layout()
plt.show()

base.groupby('Financial Year').Count.sum().plot.bar(title='Financial year totals (edge years incomplete)')
plt.tight_layout()
plt.show()

# Create calendar features and historical features without using future counts.
def features(data):
    out = data.sort_values(['Borough_SNT','Month_Year']).copy()
    g = out.groupby('Borough_SNT').Count
    out['month'] = out.Month_Year.dt.month
    out['year'] = out.Month_Year.dt.year
    out['financial_year_start'] = out.year - (out.month < 4).astype(int)
    for lag in [1,2,3,6,12]:
        out[f'lag_{lag}'] = g.shift(lag)
    out['rolling_3'] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    out['rolling_6'] = g.transform(lambda s: s.shift(1).rolling(6).mean())
    return out

numeric = ['month','year','financial_year_start','lag_1','lag_2','lag_3','lag_6','lag_12','rolling_3','rolling_6']

boroughs = sorted(panel.Borough_SNT.unique())

# Encode borough names and combine them with numerical features.
def design(data):
    ids = pd.get_dummies(pd.Categorical(data.Borough_SNT, categories=boroughs), prefix='borough', dtype=int)
    ids.index = data.index
    return pd.concat([data[numeric], ids], axis=1)

f = features(panel).dropna(subset=numeric).reset_index(drop=True)

display(f.head())

# Reserve the final six months for testing.
cutoff = months[-6]

train = f[f.Month_Year < cutoff].copy()

test = f[f.Month_Year >= cutoff].copy()

# Prepare model inputs for training and testing.
X_train, X_test = design(train), design(test)

# Extract the target crime counts.
y_train, y_test = train.Count, test.Count

print('Train:', train.Month_Year.min(), train.Month_Year.max(), len(train))

print('Test:', test.Month_Year.min(), test.Month_Year.max(), len(test))

assert train.Month_Year.max() < test.Month_Year.min()