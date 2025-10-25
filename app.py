from flask import Flask, render_template, request, jsonify
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained LightGBM model and LabelEncoder
with open('lightgbm_multioutput_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('crop_type_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get form data
    data = {
        'Temperature': [float(request.form['Temperature'])],
        'Humidity': [float(request.form['Humidity'])],
        'Soil Moisture': [float(request.form['Soil_Moisture'])],
        'Light': [float(request.form['Light'])],
        'CO2': [float(request.form['CO2'])],
        'Crop Type': [request.form['Crop_Type']],
        'Time': [int(request.form['Time'])],
        'Growth Day': [int(request.form['Growth_Day'])],
        'External Temp': [float(request.form['External_Temp'])]
    }

    # Convert to DataFrame
    df = pd.DataFrame(data)

    # Transform categorical feature
    df['Crop Type'] = le.transform(df['Crop Type'])

    # Predict
    prediction = model.predict(df)
    fan, pump, light_on = (prediction[0] > 0.5).astype(int)

    # Return JSON response for AJAX
    return jsonify({
        'fan': bool(fan),
        'pump': bool(pump),
        'light': bool(light_on)
    })

if __name__ == "__main__":
    app.run(debug=True)
