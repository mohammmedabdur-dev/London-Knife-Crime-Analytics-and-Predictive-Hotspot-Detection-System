import pandas as pd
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
# Encode borough names and combine them with numerical features.
def design(data, boroughs, numeric):
    ids = pd.get_dummies(pd.Categorical(data.Borough_SNT, categories=boroughs), prefix='borough', dtype=int)
    ids.index = data.index
    return pd.concat([data[numeric], ids], axis=1)
