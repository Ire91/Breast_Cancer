import numpy as np
import pickle
from flask import Flask, request, render_template

app = Flask(__name__)

# Load model and scaler
model_path = 'model/breast_cancer_model.pkl'
scaler_path = 'model/scaler.pkl'

with open(model_path, 'rb') as f:
    model = pickle.load(f)

with open(scaler_path, 'rb') as f:
    scaler = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        features = [
            float(request.form['radius_mean']),
            float(request.form['texture_mean']),
            float(request.form['perimeter_mean']),
            float(request.form['area_mean']),
            float(request.form['smoothness_mean'])
        ]
        
        # Preprocess
        final_features = [np.array(features)]
        final_features_scaled = scaler.transform(final_features)
        
        # Predict
        prediction = model.predict(final_features_scaled)
        output = 'Malignant' if prediction[0] == 1 else 'Benign'
        
        return render_template('index.html', prediction_text='Prediction: Tumor is {}'.format(output))
    except Exception as e:
        return render_template('index.html', prediction_text='Error: {}'.format(str(e)))

if __name__ == "__main__":
    app.run(debug=True)
