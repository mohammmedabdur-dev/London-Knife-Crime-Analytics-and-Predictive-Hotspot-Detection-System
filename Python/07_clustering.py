from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 110, globals())
run_cells(113, 166, globals())

# Calculate historical crime statistics for each borough.
def profiles(data):
    p = data.groupby('Borough_SNT').Count.agg(['mean','std']).rename(columns={'mean':'Mean','std':'Std'})
    p['Recent'] = data.sort_values('Month_Year').groupby('Borough_SNT').tail(3).groupby('Borough_SNT').Count.mean()
    return p

profile = profiles(panel[panel.Month_Year < cutoff])

cluster_scaler = StandardScaler()

# Standardize the clustering features.
z = cluster_scaler.fit_transform(profile)

km = KMeans(n_clusters=3,n_init=10,random_state=SEED)

# Fit K-Means and assign cluster labels.
profile['Cluster'] = km.fit_predict(z)

order = profile.groupby('Cluster').Mean.mean().sort_values().index

labels = dict(zip(order,['Lower count','Medium count','Higher count']))

profile['Pattern'] = profile.Cluster.map(labels)

print('Silhouette:', silhouette_score(z,profile.Cluster))

display(profile.sort_values('Mean',ascending=False))

for label, group in profile.groupby('Pattern'):
    plt.scatter(group.Mean,group.Std,label=label)
plt.xlabel('Mean monthly count')
plt.ylabel('Standard deviation')
plt.legend()
plt.show()