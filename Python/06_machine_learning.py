from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 110, globals())
run_cells(113, 166, globals())

# Calculate count thresholds using training data only.
q1,q2 = y_train.quantile([1/3,2/3])

classes = ['Lower','Medium','Higher']

# Convert counts into relative bands using fixed training thresholds.
assert q1 < q2, 'Training quantiles coincide; three distinct bands cannot be defined.'
def bands(values):
    return np.asarray(pd.cut(values, [-np.inf,q1,q2,np.inf], labels=classes).astype(str))

yc_train,yc_test = bands(y_train),bands(y_test)

classifiers = {'Logistic Regression':make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)), 'Random Forest':RandomForestClassifier(n_estimators=150,max_depth=8,random_state=SEED)}

# Train the model using the prepared training data.
classifiers['Logistic Regression'].fit(X_train,yc_train)

# Generate predictions using the trained model.
p = classifiers['Logistic Regression'].predict(X_test)

print('Accuracy:',accuracy_score(yc_test,p),'Macro F1:',f1_score(yc_test,p,average='macro'))
print(classification_report(yc_test,p,labels=classes,zero_division=0))
classification_scores = [{'Model':'Logistic Regression','Accuracy':accuracy_score(yc_test,p),'Macro_F1':f1_score(yc_test,p,average='macro',zero_division=0)}]

ConfusionMatrixDisplay.from_predictions(yc_test,p,labels=classes)
plt.title('Logistic Regression')
plt.show()

# Train the model using the prepared training data.
classifiers['Random Forest'].fit(X_train,yc_train)

# Generate predictions using the trained model.
p = classifiers['Random Forest'].predict(X_test)

# Evaluate Random Forest classification performance.
print("Accuracy:", accuracy_score(yc_test, p))
print("Macro F1:", f1_score(yc_test, p, average="macro"))
print(classification_report(yc_test, p, labels=classes, zero_division=0))
classification_scores.append({'Model':'Random Forest','Accuracy':accuracy_score(yc_test,p),'Macro_F1':f1_score(yc_test,p,average='macro',zero_division=0)})

ConfusionMatrixDisplay.from_predictions(yc_test,p,labels=classes)
plt.title('Random Forest')
plt.show()