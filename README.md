# climate-cast

Creating a real-time weather prediction API utilizing machine learning is a comprehensive task. Below is a foundational Python program illustrating how you might structure such an API using the Flask framework. The program will assume the existence of a pre-trained machine learning model for weather prediction, which you would replace with your own model.

```python
from flask import Flask, request, jsonify
import joblib  # Assuming we persist our ML model using joblib
import numpy as np
import logging

app = Flask(__name__)

# Load the pre-trained machine learning model
try:
    model = joblib.load("weather_prediction_model.pkl")
except FileNotFoundError as e:
    logging.error("Model file not found: %s", str(e))
    model = None

def predict_weather(features):
    """Use the loaded ML model to predict weather condition based on input features."""
    if model is None:
        logging.error("Model is not loaded. Cannot perform prediction.")
        return None
    
    try:
        prediction = model.predict(np.array(features).reshape(1, -1))
        return prediction[0]
    except Exception as e:
        logging.error("Error in prediction: %s", str(e))
        return None

@app.route('/predict', methods=['POST'])
def predict():
    """API endpoint to return weather prediction."""
    data = request.get_json()

    # Example required fields in the JSON request payload
    required_fields = ['latitude', 'longitude', 'time_of_day', 'day_of_week']
    
    if not all(field in data for field in required_fields):
        missing_fields = [field for field in required_fields if field not in data]
        logging.error("Missing fields in request data: %s", missing_fields)
        return jsonify({"error": "Missing required fields: " + ", ".join(missing_fields)}), 400
    
    try:
        # Extract and prepare features for prediction
        latitude = float(data['latitude'])
        longitude = float(data['longitude'])
        time_of_day = float(data['time_of_day']) # represented as a float value, e.g., 14.5 for 2:30 PM
        day_of_week = float(data['day_of_week']) # 0 for Monday, 6 for Sunday

        features = [latitude, longitude, time_of_day, day_of_week]

        # Get prediction
        prediction = predict_weather(features)
        if prediction is None:
            return jsonify({"error": "Failed to make a prediction"}), 500
        
        return jsonify({"prediction": prediction})
    except ValueError as e:
        logging.error("Invalid data format: %s", str(e))
        return jsonify({"error": "Invalid data format"}), 400

@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Resource not found"}), 404

@app.errorhandler(500)
def internal_server_error(e):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO)
    app.run(debug=True, host='0.0.0.0', port=5000)
```

### Key Components of the Program:

1. **Flask Setup**: This code uses Flask to create a REST API that can receive JSON requests.

2. **Model Loading**: The program tries to load a pre-trained model. It assumes that the model is serialized using `joblib` and named `weather_prediction_model.pkl`.

3. **Prediction Logic**: Defines a `predict_weather` function, which calls the ML model to make predictions based on input features.

4. **API Endpoint**: The `/predict` endpoint expects a POST request with JSON containing specific fields (`latitude`, `longitude`, `time_of_day`, `day_of_week`). It returns a prediction or an error message.

5. **Error Handling**: Comprehensive error handling, logging, and appropriate HTTP response codes for common errors like missing data, invalid input, model loading issues, and internal server errors.

6. **Logging**: Basic logging is set up to track errors and information during requests. 

For the above program to work in a real-world scenario, ensure that you have a valid and trained ML model, handle all possible edge cases related to input handling, and provide a suitable environment for the Flask app to run (network, security configurations, etc.).