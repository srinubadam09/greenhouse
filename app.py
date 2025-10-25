from flask import Flask, render_template, jsonify
import pickle
import pandas as pd
import paho.mqtt.client as mqtt
import random
from datetime import datetime

app = Flask(__name__)

# Load trained LightGBM model and LabelEncoder
with open('lightgbm_multioutput_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('crop_type_encoder.pkl', 'rb') as f:
    le = pickle.load(f)

# Dictionary to store latest sensor data
sensor_data = {
    'Temperature': 25.0,
    'Humidity': 50.0,
    'Soil Moisture': 30.0,
    'Light': 500.0,
    'External Temp': 25.0
}

# MQTT Setup
MQTT_BROKER = "broker.hivemq.com"  # Use your broker IP if needed
MQTT_PORT = 1883
MQTT_TOPICS = [("greenhouse/temperature", 0), 
               ("greenhouse/humidity", 0), 
               ("greenhouse/soil", 0), 
               ("greenhouse/light", 0)]

def on_connect(client, userdata, flags, rc):
    print("Connected to MQTT broker with result code "+str(rc))
    client.subscribe(MQTT_TOPICS)

def on_message(client, userdata, msg):
    topic = msg.topic
    value = float(msg.payload.decode())
    if topic == "greenhouse/temperature":
        sensor_data['Temperature'] = value
        sensor_data['External Temp'] = value  # external temp = sensor temp
    elif topic == "greenhouse/humidity":
        sensor_data['Humidity'] = value
    elif topic == "greenhouse/soil":
        sensor_data['Soil Moisture'] = value
    elif topic == "greenhouse/light":
        sensor_data['Light'] = value

# Start MQTT client
mqtt_client = mqtt.Client()
mqtt_client.on_connect = on_connect
mqtt_client.on_message = on_message
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
mqtt_client.loop_start()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict_auto", methods=["GET"])
def predict_auto():
    # Random CO2 between 50-60
    co2 = round(random.uniform(50,60),2)
    # Crop type fixed
    crop = "Tomato"
    # Time from laptop
    current_time = datetime.now().hour
    # Growth day fixed
    growth_day = 10

    # Prepare dataframe
    df = pd.DataFrame({
        'Temperature': [sensor_data['Temperature']],
        'Humidity': [sensor_data['Humidity']],
        'Soil Moisture': [sensor_data['Soil Moisture']],
        'Light': [sensor_data['Light']],
        'CO2': [co2],
        'Crop Type': [crop],
        'Time': [current_time],
        'Growth Day': [growth_day],
        'External Temp': [sensor_data['External Temp']]
    })

    # Transform crop type
    df['Crop Type'] = le.transform(df['Crop Type'])

    # Predict
    prediction = model.predict(df)
    fan, pump, light_on = (prediction[0] > 0.5).astype(int)

    return jsonify({
        'Temperature': sensor_data['Temperature'],
        'Humidity': sensor_data['Humidity'],
        'Soil Moisture': sensor_data['Soil Moisture'],
        'Light': sensor_data['Light'],
        'CO2': co2,
        'Time': current_time,
        'Growth Day': growth_day,
        'Fan': bool(fan),
        'Pump': bool(pump),
        'Light ON': bool(light_on)
    })

if __name__ == "__main__":
    app.run(debug=True)
