from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 110, globals())
run_cells(113, 166, globals())

# Import NLP libraries
from nltk.tokenize import RegexpTokenizer
from nltk.stem import PorterStemmer
from nltk.probability import FreqDist

tokenizer = RegexpTokenizer(r'[A-Za-z]+')

stemmer = PorterStemmer()

labels_df = pd.DataFrame({'Category':sorted(df['Crime Subtype'].unique())})

# Tokenize each distinct crime category.
labels_df['Tokens'] = labels_df.Category.apply(lambda s: tokenizer.tokenize(s.lower()))

# Apply stemming to the category tokens.
labels_df['Stems'] = labels_df.Tokens.apply(lambda tokens:[stemmer.stem(t) for t in tokens])

display(labels_df)

frequency = FreqDist(t for tokens in labels_df.Tokens for t in tokens)

pd.Series(dict(frequency.most_common())).plot.bar(title='Words across distinct crime category labels')
plt.tight_layout()
plt.show()

# Define synthetic text templates for each category.
templates = {
    'Knife Crime': [
        'A knife-related offence with injury status unspecified was recorded in {borough} during {month}.',
        'Police statistics for {borough} in {month} include a bladed weapon offence with injury status unspecified.',
        'An offence involving a sharp weapon with no injury details supplied appears in the {borough} monthly summary for {month}.',
        'The {month} report for {borough} lists an incident involving a blade with injury status unspecified.'
    ],
    'Knife Crime with Injury': [
        'A knife-related offence involving injury was recorded in {borough} during {month}.',
        'Police statistics for {borough} in {month} include a stabbing with physical injury.',
        'An injured victim is described in a synthetic knife offence summary for {borough} in {month}.',
        'The {month} example for {borough} describes a blade-related wound and physical injury.'
    ]
}

# Generate examples only from observed borough-month category rows.
source_text = offences[(offences['Area Type'] == 'Borough') & offences['Borough_SNT'].isin(boroughs) & offences['Crime Subtype'].isin(templates) & (offences.Count > 0)]
text_rows = []
for _, row in source_text.iterrows():
    for family, template in enumerate(templates[row['Crime Subtype']]):
        text_rows.append({'Description': template.format(borough=row.Borough_SNT, month=row.Month_Year.strftime('%B %Y')), 'Category': row['Crime Subtype'], 'Template_Family': family, 'Synthetic': True})
synthetic_text = pd.DataFrame(text_rows).drop_duplicates().reset_index(drop=True)

display(synthetic_text.head())
display(synthetic_text.Category.value_counts())

def preprocess_text(text):
    return ' '.join(stemmer.stem(token) for token in tokenizer.tokenize(text.lower()))

synthetic_text['Processed_Text'] = synthetic_text.Description.apply(preprocess_text)

# Hold out the fourth template family for evaluation.
text_train = synthetic_text[synthetic_text.Template_Family < 3]
text_test = synthetic_text[synthetic_text.Template_Family == 3]
text_model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=1000))

text_model.fit(text_train.Processed_Text, text_train.Category)

text_predictions = text_model.predict(text_test.Processed_Text)

nlp_metrics = pd.DataFrame([{'Accuracy': accuracy_score(text_test.Category, text_predictions), 'Macro_F1': f1_score(text_test.Category, text_predictions, average='macro')}])
display(nlp_metrics)
print(classification_report(text_test.Category, text_predictions, zero_division=0))

ConfusionMatrixDisplay.from_predictions(text_test.Category, text_predictions, xticks_rotation=20)
plt.tight_layout()
plt.show()

nlp_output = ROOT / "Results"
nlp_output.mkdir(exist_ok=True)
synthetic_text.to_csv(nlp_output / 'synthetic_crime_descriptions.csv', index=False)
nlp_metrics.to_csv(nlp_output / 'nlp_metrics.csv', index=False)
joblib.dump(text_model, ROOT / 'Models/nlp_model.joblib')