# training.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import pickle

# Step 1: Load and clean the data
data = pd.read_csv('data.csv')
data['autism'] = data['autism'].apply(lambda x: 1 if x == 'Yes' else 0)  # Convert 'Yes'/'No' to 1/0

# Step 2: Define features and target
X = data.drop(columns=['autism'])  # Features
y = data['autism']  # Target

# Define preprocessing for numerical and categorical features
num_features = ['age']
cat_features = ['gender', 'jaundice', 'family_autism', 'eye_contact', 'social_behavior', 'repetitive_behavior']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), num_features),
        ('cat', OneHotEncoder(), cat_features)])

# Step 3: Define models and pipelines
models = {
    'RandomForest': RandomForestClassifier(),
    'GradientBoosting': GradientBoostingClassifier(),
    'LogisticRegression': LogisticRegression(),
    'SVM': SVC()
}

best_model = None
best_accuracy = 0

# Train each model and select the best one
for model_name, model in models.items():
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"{model_name} Accuracy: {accuracy:.2f}")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = pipeline

# Step 4: Save the best model
with open('model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"Best Model: {best_model} with Accuracy: {best_accuracy:.2f}")
