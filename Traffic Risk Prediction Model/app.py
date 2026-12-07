from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/risk_model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/predict-page")
def predict_page():
    return render_template("predict.html")

@app.route("/predict", methods=["POST"])
def predict():

    # Get inputs from form
    hour = int(request.form.get("hour", 0))
    daytype = int(request.form.get("daytype", 0))
    temperature = float(request.form.get("temperature", 0))
    humidity = float(request.form.get("humidity", 0))
    visibility = float(request.form.get("visibility", 0))
    wind_speed = float(request.form.get("wind_speed", 0))
    distance = float(request.form.get("distance", 0))
    traffic_signal = int(request.form.get("traffic_signal", 0))

    # Create feature array (8 features only)
    features = np.array([[
        hour,
        daytype,
        temperature,
        humidity,
        visibility,
        wind_speed,
        distance,
        traffic_signal
    ]])

    print("Feature vector shape:", features.shape)

    # Predict
    prediction = model.predict(features)[0]

    if prediction == 0:
        result = "LOW RISK "
    elif prediction == 1:
        result = "MEDIUM RISK "
    else:
        result = "HIGH RISK "

    return render_template(
    "predict.html",
    prediction=result,
    summary={
        "Hour": hour,
        "Day Type": "Weekend" if daytype == 1 else "Weekday",
        "Temperature (°F)": temperature,
        "Humidity (%)": humidity,
        "Visibility (mi)": visibility,
        "Wind Speed (mph)": wind_speed,
        "Distance (mi)": distance,
        "Traffic Signal": "Present" if traffic_signal == 1 else "Not Present"
    }
)


if __name__ == "__main__":
    app.run(debug=True)






