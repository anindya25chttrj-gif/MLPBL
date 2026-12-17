from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import numpy as np
import os

app = Flask(__name__)
CORS(app) 


current_dir = os.path.dirname(os.path.realpath(__name__))
model_path = os.path.join(current_dir, 'model.pkl')
with open(model_path, 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    scaler = data['scaler']

@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "Heart Disease Prediction API is active on Vercel."})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        
        data = request.get_json()
        
        
        features = [
            float(data.get('age')),
            float(data.get('sex')),
            float(data.get('cp')),
            float(data.get('trestbps')),
            float(data.get('chol')),
            float(data.get('fbs')),
            float(data.get('restecg')),
            float(data.get('thalach')),
            float(data.get('exang')),
            float(data.get('oldpeak')),
            float(data.get('slope')),
            float(data.get('ca')),
            float(data.get('thal'))
        ]
        
        features_array = np.array(features).reshape(1, -1)
        features_scaled = scaler.transform(features_array)
        

        prediction = model.predict(features_scaled)
        probability = model.predict_proba(features_scaled)[0][1]
        
        return jsonify({
            "prediction": int(prediction[0]),
            "probability": round(float(probability), 4),
            "status": "High Risk" if prediction[0] == 1 else "Low Risk"
        })
        
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
