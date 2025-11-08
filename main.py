# Importing libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

# Importing dataset
df = pd.read_csv('spam.tsv', sep='\t')

# Uniforming distribution of two classes
ham = df[df['label'] == 'ham']
spam = df[df['label'] == 'spam']
ham = ham.sample(spam.shape[0])
data = pd.concat([ham, spam])

# Splitting dataset to training set and test set
X_train, X_test, y_train, y_test = train_test_split(data['message'], data['label'], test_size=0.3, random_state=0, shuffle=True)

# Creating a pipeline from TF-IDF vectorizer model and random forest classifier model
classifier = Pipeline([("tfidf", TfidfVectorizer()), ("classifier", RandomForestClassifier(n_estimators=100))])

# Applying the pipeline
classifier.fit(X_train, y_train)

# Predicting test set results
y_pred = classifier.predict(X_test)

# Printing Evaluation metrics of the test set results
print(f"Accuracy : {accuracy_score(y_test, y_pred)}\n")
print("Confusion matrix :")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report : ")
print(classification_report(y_test, y_pred))

# Testing the model with new inputs
test1 = ['Hello, You are learning natural Language Processing']
test2 = ['Hope you are doing good and learning new things !']
test3 = ['Congratulations, You won a lottery ticket worth $1 Million ! To claim call on 446677']

# Printing results of new inputs
print(f"test 1 result : {classifier.predict(test1)}")
print(f"test 2 result : {classifier.predict(test2)}")
print(f"test 3 result : {classifier.predict(test3)}")