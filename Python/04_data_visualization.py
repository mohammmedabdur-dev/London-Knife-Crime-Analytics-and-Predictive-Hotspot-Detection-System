from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 30, globals())

offences_df = clean_df[clean_df['Measure'] == 'Offences'].copy()

print("Offences dataset shape:", offences_df.shape)
print("Measures present:")
print(offences_df['Measure'].value_counts())

#calculating offences total sum mean and max:
print("Total offence records:", len(offences_df))
print("Total knife-crime offences:", offences_df['Count'].sum())
print("Average offences per record:", offences_df['Count'].mean())
print("Maximum offences in a single record:", offences_df['Count'].max())

print("\nOffence count statistics:")
print(offences_df['Count'].describe())

monthly_offences = (
    offences_df
    .groupby('Month_Year')['Count']
    .sum()
    .reset_index()
)

print(monthly_offences)

print("Number of months:", monthly_offences['Month_Year'].nunique())

print("\nFirst 5 months:")
print(monthly_offences.head())

print("\nLast 5 months:")
print(monthly_offences.tail())

highest_month = monthly_offences.loc[
    monthly_offences['Count'].idxmax()
]

lowest_month = monthly_offences.loc[
    monthly_offences['Count'].idxmin()
]

print("Highest offence month:")
print(highest_month)

print("\nLowest offence month:")
print(lowest_month)

average_monthly = monthly_offences['Count'].mean()

print("Average monthly offences:", average_monthly)

first_month = monthly_offences.iloc[0]
last_month = monthly_offences.iloc[-1]

percentage_change = (
    (last_month['Count'] - first_month['Count'])
    / first_month['Count']
) * 100

print("First month:", first_month['Month_Year'])
print("First month offences:", first_month['Count'])

print("\nLast month:", last_month['Month_Year'])
print("Last month offences:", last_month['Count'])

print("\nPercentage change:", percentage_change, "%")

#Question 1 :
plt.figure(figsize=(14, 6))

plt.plot(
    monthly_offences['Month_Year'],
    monthly_offences['Count'],
    marker='o',
    linewidth=2,
    label='Monthly Offences'
)

plt.axhline(
    y=average_monthly,
    linestyle='--',
    linewidth=2,
    label=f'Average: {average_monthly:.0f}'
)

plt.title(
    'Monthly Knife-Crime Offences\n(August 2022 – July 2026)',
    fontsize=16
)

plt.xlabel('Month')
plt.ylabel('Number of Offences')

plt.xticks(rotation=45)

plt.grid(True, alpha=0.3)
plt.legend()

plt.tight_layout()
plt.show()

above_average = monthly_offences[
    monthly_offences['Count'] > average_monthly
]

print("Months above average:")
print(above_average)

print(
    "Number of months above average:",
    len(above_average)
)


financial_year_offences = (
    offences_df
    .groupby('Financial Year')['Count']
    .sum()
    .reset_index()
)

print(financial_year_offences)

financial_year_summary = (
    offences_df
    .groupby('Financial Year')
    .agg(
        Total_Offences=('Count', 'sum'),
        Records=('Count', 'count')
    )
    .reset_index()
)

print(financial_year_summary)

highest_financial_year = financial_year_summary.loc[
    financial_year_summary['Total_Offences'].idxmax()
]

print("Financial year with highest offences:")
print(highest_financial_year)

lowest_financial_year = financial_year_summary.loc[
    financial_year_summary['Total_Offences'].idxmin()
]

print("\nFinancial year with lowest offences:")
print(lowest_financial_year)

fy_order = [
    'fy22-23',
    'fy23-24',
    'fy24-25',
    'fy25-26',
    'fy26-27'
]

financial_year_summary['Financial Year'] = pd.Categorical(
    financial_year_summary['Financial Year'],
    categories=fy_order,
    ordered=True
)

financial_year_summary = (
    financial_year_summary
    .sort_values('Financial Year')
    .reset_index(drop=True)
)

print(financial_year_summary)

financial_year_summary['Percentage_Change'] = (
    financial_year_summary['Total_Offences']
    .pct_change() * 100
)

print(financial_year_summary)

complete_fy = financial_year_summary[
    financial_year_summary['Financial Year'].isin([
        'fy23-24',
        'fy24-25',
        'fy25-26'
    ])
].copy()

print("Complete financial years:")
print(complete_fy)

highest_complete_fy = complete_fy.loc[
    complete_fy['Total_Offences'].idxmax()
]

print("\nHighest complete financial year:")
print(highest_complete_fy)

first_complete = complete_fy.iloc[0]['Total_Offences']
last_complete = complete_fy.iloc[-1]['Total_Offences']

overall_change = (
    (last_complete - first_complete)
    / first_complete
) * 100

print("FY23-24 offences:", first_complete)
print("FY25-26 offences:", last_complete)
print("Overall change:", overall_change, "%")

plt.figure(figsize=(10, 6))

bars = plt.bar(
    complete_fy['Financial Year'].astype(str),
    complete_fy['Total_Offences']
)

plt.title(
    'Total Knife-Crime Offences by Financial Year\n(Complete Financial Years)',
    fontsize=16
)

plt.xlabel('Financial Year')
plt.ylabel('Total Number of Offences')

plt.grid(
    axis='y',
    alpha=0.3
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f'{int(height):,}',
        ha='center',
        va='bottom',
        fontsize=10
    )

plt.tight_layout()
plt.show()

#Question 3 :
# Filter only offence records at Borough level
borough_only = clean_df[
    (clean_df['Measure'] == 'Offences') &
    (clean_df['Area Type'] == 'Borough')
].copy()

# Total knife-crime offences by borough
borough_offences = (
    borough_only
    .groupby('Borough_SNT')['Count']
    .sum()
    .reset_index()
    .sort_values('Count', ascending=False)
)

borough_offences.head(10)

# Top 10 boroughs
top_10_boroughs = borough_offences.head(10)

print(top_10_boroughs)

plt.figure(figsize=(12, 6))

bars = plt.bar(
    top_10_boroughs['Borough_SNT'],
    top_10_boroughs['Count']
)

plt.title('Top 10 Boroughs by Total Knife-Crime Offences')
plt.xlabel('Borough')
plt.ylabel('Total Knife-Crime Offences')

plt.xticks(rotation=45, ha='right')

# Add values on bars
for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{int(bar.get_height()):,}',
        ha='center',
        va='bottom'
    )

plt.tight_layout()
plt.show()

highest_borough = borough_offences.iloc[0]

print("Highest-crime borough:")
print(highest_borough)

# Filter only Safer Neighbourhood Team offence records
snt_only = clean_df[
    (clean_df['Measure'] == 'Offences') &
    (clean_df['Area Type'] == 'Safer Neighbourhood Teams')
].copy()

snt_only.head()

# Total knife-crime offences by Safer Neighbourhood Team
snt_offences = (
    snt_only
    .groupby('Area Name')['Count']
    .sum()
    .reset_index()
    .sort_values('Count', ascending=False)
)

snt_offences.head(15)

# Top 10 Safer Neighbourhood Teams
top_10_snt = snt_offences.head(10)

print(top_10_snt)

plt.figure(figsize=(12, 6))

snt_viz = top_10_snt[
    top_10_snt['Area Name'] != 'Unknown'
].head(10)

bars = plt.bar(
    snt_viz['Area Name'],
    snt_viz['Count']
)

plt.title('Top 10 Safer Neighbourhood Teams by Total Knife-Crime Offences')
plt.xlabel('Safer Neighbourhood Team')
plt.ylabel('Total Knife-Crime Offences')

plt.xticks(rotation=45, ha='right')

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{int(bar.get_height()):,}',
        ha='center',
        va='bottom'
    )

plt.tight_layout()
plt.show()

highest_snt = snt_offences.iloc[0]

print("Safer Neighbourhood Team with the highest number of offences:")
print(highest_snt)

# Question 5: Which knife-crime subtype is most common?
# Use offence records only.
subtype_offences = offences_df.copy()

subtype_offences.head()

# Total offences by Crime Subtype
crime_subtype = (
    subtype_offences
    .groupby('Crime Subtype')['Count']
    .sum()
    .reset_index()
    .sort_values('Count', ascending=False)
)

print(crime_subtype)

# Calculate percentage contribution of each crime subtype
# Display total offences by crime subtype
print("Knife-Crime Offences by Crime Subtype:")
print(crime_subtype[['Crime Subtype', 'Count']])

plt.figure(figsize=(12, 6))

bars = plt.bar(
    crime_subtype['Crime Subtype'],
    crime_subtype['Count']
)

plt.title('Distribution of Knife Crime by Crime Subtype')
plt.xlabel('Crime Subtype')
plt.ylabel('Total Offences')

plt.xticks(rotation=45, ha='right')

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{int(bar.get_height()):,}',
        ha='center',
        va='bottom'
    )

plt.tight_layout()
plt.show()

highest_subtype = crime_subtype.iloc[0]

print("Most common knife-crime subtype:")
print(highest_subtype)

# Question 6: How does knife crime with injury compare with overall knife crime?
# Use offence records only.
injury_offences = offences_df.copy()

injury_offences.head()

# Check available crime subtypes
print(injury_offences['Crime Subtype'].unique())

# Total offences by crime subtype
injury_count = crime_subtype.loc[
    crime_subtype['Crime Subtype'] == 'Knife Crime with Injury',
    'Count'
].iloc[0]

overall_knife_crime = crime_subtype.loc[
    crime_subtype['Crime Subtype'] == 'Knife Crime',
    'Count'
].iloc[0]

print("Knife Crime:", overall_knife_crime)
print("Knife Crime with Injury:", injury_count)

# Compare overall knife crime with knife crime with injury

injury_comparison = pd.DataFrame({
    'Crime Category': [
        'Knife Crime',
        'Knife Crime with Injury'
    ],
    'Count': [
        overall_knife_crime,
        injury_count
    ]
})

# Percentage of the overall Knife Crime count represented by each category.
injury_comparison['Percentage_of_Overall'] = (
    injury_comparison['Count'] / overall_knife_crime
) * 100

# Share within the two-category comparison.
injury_comparison['Share_of_Comparison'] = (
    injury_comparison['Count'] /
    injury_comparison['Count'].sum()
) * 100

print("Knife Crime vs Knife Crime with Injury:")
print(injury_comparison)

print(
    f"Knife Crime with Injury represents "
    f"{(injury_count / overall_knife_crime) * 100:.2f}% "
    f"of the overall Knife Crime count."
)


categories = ['Knife Crime', 'Knife Crime with Injury']
counts = [overall_knife_crime, injury_count]

plt.figure(figsize=(8, 5))
plt.bar(categories, counts)

plt.title('Knife Crime vs Knife Crime with Injury')
plt.xlabel('Crime Category')
plt.ylabel('Number of Offences')
plt.xticks(rotation=15)

plt.tight_layout()
plt.show()

print("Knife Crime:", overall_knife_crime)
print("Knife Crime with Injury:", injury_count)

# Question 7: Is there a seasonal pattern in knife crime?
# Filter only offence records.
monthly_offences = offences_df.copy()

monthly_offences.head()

# Extract month number and month name
monthly_offences['Month'] = monthly_offences['Month_Year'].dt.month
monthly_offences['Month_Name'] = monthly_offences['Month_Year'].dt.month_name()

monthly_offences[['Month_Year', 'Month', 'Month_Name']].head()

# Total knife-crime offences by month of year
monthly_pattern = (
    monthly_offences
    .groupby(['Month', 'Month_Name'])['Count']
    .sum()
    .reset_index()
    .sort_values('Month')
)

print(monthly_pattern)

# Rank months by total offences
monthly_ranked = monthly_pattern.sort_values(
    'Count',
    ascending=False
)

print(monthly_ranked)

plt.figure(figsize=(12, 6))

bars = plt.bar(
    monthly_pattern['Month_Name'],
    monthly_pattern['Count']
)

plt.title('Knife-Crime Offences by Month')
plt.xlabel('Month')
plt.ylabel('Total Knife-Crime Offences')

plt.xticks(rotation=45)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f'{int(bar.get_height()):,}',
        ha='center',
        va='bottom'
    )

plt.tight_layout()
plt.show()

highest_month = monthly_ranked.iloc[0]
lowest_month = monthly_ranked.iloc[-1]

print("Highest month:")
print(highest_month)

print("\nLowest month:")
print(lowest_month)

# Question 8: Which areas show the greatest variation in knife crime?
# Use offence records only.
area_time = offences_df.copy()

area_time.head()

# Total offences for each area in each month
area_monthly = (
    area_time
    .groupby(['Borough_SNT', 'Month_Year'])['Count']
    .sum()
    .reset_index()
)

area_monthly.head()

# Calculate monthly variation (standard deviation) for each area.
# Use offence records only and exclude non-geographical/unknown areas.

valid_area_monthly = area_monthly[
    ~area_monthly['Borough_SNT'].isin([
        'Unknown',
        'N/K (Legacy Only)',
        'N/K (Legacy Only) N/K'
    ])
].copy()

variation = (
    valid_area_monthly
    .groupby('Borough_SNT')['Count']
    .agg(
        Mean='mean',
        Std_Dev='std',
        Min='min',
        Max='max',
        Months='count'
    )
    .dropna(subset=['Std_Dev'])
    .sort_values('Std_Dev', ascending=False)
)

print("Areas with the greatest monthly variation:")
print(variation.head(10))

highest_variation = variation.iloc[0]

print("Area with the greatest variation in knife-crime offences:")
print(highest_variation)


top_variation = variation.head(10)

plt.figure(figsize=(10, 6))
plt.bar(top_variation.index, top_variation['Std_Dev'])

plt.title('Top 10 Areas with Greatest Variation in Monthly Knife-Crime Offences')
plt.xlabel('Area')
plt.ylabel('Standard Deviation of Monthly Offences')
plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.show()

# Question 9: What percentage of total knife crime is contributed by the highest-crime areas?

# Filter only offence records.
area_offences = offences_df.copy()

area_offences.head()

# Calculate total knife-crime offences for each known area.
valid_area_offences = area_offences[
    ~area_offences['Borough_SNT'].isin([
        'Unknown',
        'N/K (Legacy Only)',
        'N/K (Legacy Only) N/K'
    ])
].copy()

area_totals = (
    valid_area_offences
    .groupby('Borough_SNT')['Count']
    .sum()
    .sort_values(ascending=False)
)

print("Top 10 areas by total knife-crime offences:")
print(area_totals.head(10))

# Calculate total knife-crime offences across the known geographical areas.
total_knife_crime = area_totals.sum()

# Top 5 areas
top_5_total = area_totals.head(5).sum()
top_5_percentage = (top_5_total / total_knife_crime) * 100

# Top 10 areas
top_10_total = area_totals.head(10).sum()
top_10_percentage = (top_10_total / total_knife_crime) * 100

print(f"Total knife-crime offences in known areas: {total_knife_crime:,}")
print(f"Top 5 areas: {top_5_total:,} offences ({top_5_percentage:.2f}%)")
print(f"Top 10 areas: {top_10_total:,} offences ({top_10_percentage:.2f}%)")

# Percentage contributed by all areas outside the top 10
other_percentage = 100 - top_10_percentage

print(f"All other known areas: {other_percentage:.2f}%")

# Top 5 and Top 10 areas
top_5 = area_totals.head(5)
top_10 = area_totals.head(10)

# Calculate offence counts
top_5_count = top_5.sum()
top_10_count = top_10.sum()

# Calculate percentage contribution
top_5_percentage = (top_5_count / total_knife_crime) * 100
top_10_percentage = (top_10_count / total_knife_crime) * 100

print(f"Top 5 areas: {top_5_count:,} offences ({top_5_percentage:.2f}%)")
print(f"Top 10 areas: {top_10_count:,} offences ({top_10_percentage:.2f}%)")


categories = ['Top 10 Areas', 'All Other Areas']
percentages = [top_10_percentage, other_percentage]

plt.figure(figsize=(8, 5))

bars = plt.bar(categories, percentages)

plt.title('Contribution of Top 10 Areas to Total Knife Crime')
plt.xlabel('Area Group')
plt.ylabel('Percentage of Total Knife Crime (%)')

# Add percentage labels
for bar, value in zip(bars, percentages):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f'{value:.2f}%',
        ha='center'
    )

plt.ylim(0, 100)
plt.tight_layout()
plt.show()

print("Top 10 highest-crime areas:")
print(top_10)

#Question 10:
# Filter only offence records
hotspot_data = clean_df[
    clean_df['Measure'] == 'Offences'
].copy()

hotspot_data.head()

# Total offences for each area in each month
area_month_hotspots = (
    hotspot_data
    .groupby(['Borough_SNT', 'Month_Year'])['Count']
    .sum()
    .reset_index()
)

# Remove unknown/non-geographical areas from hotspot ranking.
area_month_hotspots = area_month_hotspots[
    ~area_month_hotspots['Borough_SNT'].isin([
        'Unknown',
        'N/K (Legacy Only)',
        'N/K (Legacy Only) N/K'
    ])
].sort_values('Count', ascending=False)

print("Top area-month knife-crime hotspots:")
print(area_month_hotspots.head(20))

# Top 10 knife-crime hotspots
top_10_hotspots = area_month_hotspots.head(10)

print(top_10_hotspots)

plt.figure(figsize=(12, 7))

labels = (
    top_10_hotspots['Borough_SNT'].astype(str)
    + ' - '
    + pd.to_datetime(top_10_hotspots['Month_Year']).dt.strftime('%b %Y')
)

bars = plt.barh(
    labels.iloc[::-1],
    top_10_hotspots['Count'].iloc[::-1]
)

plt.title('Top 10 Knife-Crime Hotspots by Area and Month')
plt.xlabel('Total Knife-Crime Offences')
plt.ylabel('Area - Month')

for bar in bars:
    plt.text(
        bar.get_width(),
        bar.get_y() + bar.get_height() / 2,
        f'{int(bar.get_width()):,}',
        va='center',
        ha='left'
    )

plt.tight_layout()
plt.show()

highest_hotspot = area_month_hotspots.iloc[0]

print("Highest knife-crime hotspot:")
print(highest_hotspot)

hotspot_area_frequency = (
    top_10_hotspots['Borough_SNT']
    .value_counts()
    .reset_index()
)

hotspot_area_frequency.columns = ['Borough_SNT', 'Number_of_Top10_Hotspots']

print(hotspot_area_frequency)

print("===== FINAL NOTEBOOK CHECK =====")
print("Dataset shape:", clean_df.shape)
print("Offence records:", len(offences_df))
print("Total offence count:", int(offences_df['Count'].sum()))
print("Duplicate rows remaining:", clean_df.duplicated().sum())
print("Missing values:")
print(clean_df.isnull().sum())

eda_output = ROOT / "Datasets"
clean_df.to_csv(eda_output / "Cleaned_Dataset.csv", index=False)