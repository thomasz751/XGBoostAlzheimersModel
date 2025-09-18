import numpy as np
import pandas as pd
import shap
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier
import matplotlib.pyplot as plt


#data frame creation
df = pd.read_csv(r"C:\Users\Thoma\Downloads\endoflife_analysis\analysis_data\combined_heart_attack_data_from_survey01_and_02\heart_attack_studies.csv")

#fixing values for XG boost

y = df[['answer']]
y = y - 1

#one hot encode education to binary
df = pd.get_dummies(df, columns=['education'])
# use most factors, find most importnant vars
#subset analysis
#xg boost everything
X = df[['race_eth', 'education_College', 'education_High school',
       'education_Less than a high school education',
       'education_More than a college education']]
#train test cv
X_train, X_val, y_train, y_val = train_test_split(X,y,train_size= 0.75,random_state=None)

# int for splitting our set
n = int(len(X_train)*0.8)

#splitting out train to save the test
X_train_fit, X_train_eval, y_train_fit, y_train_eval = X_train[:n], X_train[n:], y_train[:n], y_train[n:]

#making our model
xgb_model = XGBClassifier(n_estimators = 500, learning_rate = 0.1,verbosity = 1, random_state = None)

xgb_model.fit(X_train_fit,y_train_fit, eval_set = [(X_train_eval,y_train_eval)])

kf = KFold(n_splits=10, shuffle=True, random_state=0)

# Perform cross-validation
scores = cross_val_score(xgb_model, X, y, cv=kf, scoring='neg_mean_squared_error')

print("RMSE for each fold:", (-scores)**0.5)
print("Average RMSE:", ((-scores)**0.5).mean())

#check model
print(f"Metrics train:\n\tAccuracy score: {accuracy_score(xgb_model.predict(X_train),y_train):.4f}\nMetrics test:\n\tAccuracy score: {accuracy_score(xgb_model.predict(X_val),y_val):.4f}")



scores = cross_val_score(xgb_model, X, y, cv=kf, scoring='neg_mean_squared_error')

print("RMSE for each fold:", (-scores)**0.5)
print("Average RMSE:", ((-scores)**0.5).mean())

#check model
print(f"Metrics train:\n\tAccuracy score: {accuracy_score(xgb_model.predict(X_train),y_train):.4f}\nMetrics test:\n\tAccuracy score: {accuracy_score(xgb_model.predict(X_val),y_val):.4f}")

#SHAP
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_train)

# Plot SHAP summary
shap.summary_plot(shap_values, X_train, plot_type="bar")



