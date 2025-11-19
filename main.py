import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib 

df=pd.read_csv('data.csv')
# quick data checks
# print(df.head())
# print(df.shape)
# print(df.isnull().sum())
# print(df["diagnosis"].value_counts())

df.dropna(axis=1, how='all', inplace=True)
n_missing_rows = df.isnull().any(axis=1).sum()
if n_missing_rows:
	print(f"Dropping {n_missing_rows} rows that contain missing values")
	df = df.dropna()

df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
X = df.drop(columns=['id', 'diagnosis'])
y = df['diagnosis']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')
joblib.dump(model, 'logistic_regression_model.pkl')