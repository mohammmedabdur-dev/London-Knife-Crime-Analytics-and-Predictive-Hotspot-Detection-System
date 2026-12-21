from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from notebook_support import run_cells
from IPython.display import display
run_cells(5, 110, globals())
run_cells(113, 166, globals())

# Calculate regression performance metrics.
def metrics(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return {'MAE':mean_absolute_error(actual,predicted),'MSE':mse,'RMSE':np.sqrt(mse),'R2':r2_score(actual,predicted)}

# Compare all models using the same test data.
def comparison():
    return pd.DataFrame({name:metrics(y_test,p) for name,p in predictions.items()}).T.sort_values('MAE')

# Use the previous month count as a baseline.
predictions = {'Last month baseline': test.lag_1.to_numpy()}

models = {}

display(comparison())

models['Linear Regression'] = LinearRegression()

# Train the model using the prepared training data.
models['Linear Regression'].fit(X_train, y_train)

# Generate predictions using the trained model.
predictions['Linear Regression'] = np.maximum(0, models['Linear Regression'].predict(X_test))

display(pd.Series(metrics(y_test, predictions['Linear Regression'])))

plt.scatter(y_test, predictions['Linear Regression'], alpha=0.5)
plt.xlabel('Actual count')
plt.ylabel('Predicted count')
plt.title('Linear Regression')
plt.show()

models['Decision Tree'] = DecisionTreeRegressor(max_depth=6, random_state=SEED)

# Train the model using the prepared training data.
models['Decision Tree'].fit(X_train, y_train)

# Generate predictions using the trained model.
predictions['Decision Tree'] = np.maximum(0, models['Decision Tree'].predict(X_test))

display(pd.Series(metrics(y_test, predictions['Decision Tree'])))

plt.scatter(y_test, predictions['Decision Tree'], alpha=0.5)
plt.xlabel('Actual count')
plt.ylabel('Predicted count')
plt.title('Decision Tree')
plt.show()

models['Random Forest'] = RandomForestRegressor(n_estimators=150,max_depth=10,random_state=SEED,n_jobs=-1)

# Train the model using the prepared training data.
models['Random Forest'].fit(X_train, y_train)

# Generate predictions using the trained model.
predictions['Random Forest'] = np.maximum(0, models['Random Forest'].predict(X_test))

display(pd.Series(metrics(y_test, predictions['Random Forest'])))

plt.scatter(y_test, predictions['Random Forest'], alpha=0.5)
plt.xlabel('Actual count')
plt.ylabel('Predicted count')
plt.title('Random Forest')
plt.show()