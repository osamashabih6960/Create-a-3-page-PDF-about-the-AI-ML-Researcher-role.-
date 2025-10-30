from flask import Flask, request, jsonify
from joblib import load
import pandas as pd

app = Flask(__name__)
model = load('models/best_model.joblib')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json  # expect dict of features for single customer
    df = pd.DataFrame([data])
    proba = model.predict_proba(df)[:,1][0]
    pred = int(model.predict(df)[0])
    return jsonify({'churn_prob': float(proba), 'churn_pred': pred})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
