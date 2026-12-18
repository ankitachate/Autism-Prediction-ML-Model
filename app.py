# app.py
from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load the model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Extract form data
    age = int(request.form['age'])
    gender = request.form['gender']
    jaundice = request.form['jaundice']
    family_autism = request.form['family_autism']
    eye_contact = request.form['eye_contact']
    social_behavior = request.form['social_behavior']
    repetitive_behavior = request.form['repetitive_behavior']
    
    # Create a DataFrame with the same columns as the training set
    input_data = pd.DataFrame([[age, gender, jaundice, family_autism, eye_contact, social_behavior, repetitive_behavior]],
                              columns=['age', 'gender', 'jaundice', 'family_autism', 'eye_contact', 'social_behavior', 'repetitive_behavior'])
    
    # Predict using the model
    prediction = model.predict(input_data)
    
    # Interpret prediction
    result = "Autism Detected" if prediction[0] == 1 else "No Autism Detected"
    
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
