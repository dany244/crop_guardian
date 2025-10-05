import os
import io
import random
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image

app = Flask(__name__)
# Enable CORS for frontend communication
CORS(app) 

# --- 1. MODEL CONFIGURATION ---
# Path to your actual trained model file
MODEL_PATH = os.path.join('models', 'plant_disease_model.h5')

# CRUCIAL: These labels MUST be in the exact order the model was trained on! (38 classes)
LABELS = [
    'Apple_scab', 'Apple_Black_rot', 'Apple_Cedar_apple_rust', 'Apple_healthy',
    'Blueberry_healthy',
    'Cherry(including_sour)_Powdery_mildew', 'Cherry(including_sour)_healthy',
    'Corn(maize)_Cercospora_leaf_spot Gray_leaf_spot', 'Corn(maize)_Common_rust_',
    'Corn(maize)_Northern_Leaf_Blight', 'Corn(maize)_healthy',
    'Grape_Black_rot', 'Grape_Esca(Black_Measles)', 'Grape_Leaf_blight(Isariopsis_leaf_spot)', 'Grape_healthy',
    'Orange_Haunglongbing(Citrus_greening)',
    'Peach_Bacterial_spot', 'Peach_healthy',
    'Pepper,_bell_Bacterial_spot', 'Pepper,_bell_healthy',
    'Potato_Early_blight', 'Potato_Late_blight', 'Potato_healthy',
    'Raspberry_healthy',
    'Soybean_healthy',
    'Squash_Powdery_mildew',
    'Strawberry_Leaf_scorch', 'Strawberry_healthy',
    'Tomato_Bacterial_spot', 'Tomato_Early_blight', 'Tomato_Late_blight',
    'Tomato_Leaf_Mold', 'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites Two-spotted_spider_mite',
    'Tomato_Target_Spot', 'Tomato_Tomato_mosaic_virus', 'Tomato_Tomato_Yellow_Leaf_Curl_Virus', 'Tomato_healthy'
]

# --- 2. GLOBAL MODEL LOADING ---
try:
    # Load the model once when the Flask app starts
    model = tf.keras.models.load_model(MODEL_PATH)
    print("--- Machine Learning Model Loaded Successfully ---")
except Exception as e:
    print(f"--- ERROR: Could not load the ML model! ({e}) ---")
    print("!!! Running in DUMMY MODE. Please check the 'models/plant_disease_model.h5' file path.")
    model = None

# --- 3. CORE PREDICTION FUNCTION ---
def preprocess_and_predict(image_file):
    """Handles image preprocessing, model inference, and result decoding."""
    
    # Fallback to random choice if model didn't load
    if model is None:
        predicted_disease = random.choice(LABELS)
        confidence = random.uniform(0.5, 0.9)
        return predicted_disease, confidence

    try:
        # Read the image file from the request
        img = Image.open(io.BytesIO(image_file.read()))
        # Resize image to the expected input size (e.g., 224x224 for MobileNetV2)
        img = img.resize((224, 224))
        
        # Convert to numpy array and normalize pixel values
        img_array = np.array(img).astype('float32') / 255.0
        
        # Ensure image has 3 color channels (some models require this)
        if img_array.ndim == 2: # Grayscale image check
            img_array = np.stack((img_array,)*3, axis=-1)
            
        # Add batch dimension (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)

        # Make prediction
        # Setting verbose=0 to suppress TensorFlow log spam
        predictions = model.predict(img_array, verbose=0)
        
        # Get the highest confidence class
        predicted_index = np.argmax(predictions[0])
        predicted_disease = LABELS[predicted_index]
        confidence = float(predictions[0][predicted_index])

        return predicted_disease, confidence

    except Exception as e:
        print(f"Error during prediction or preprocessing: {e}")
        # Return an error indicator
        return "Prediction_Error", 0.0


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part'}), 400
    
    file = request.files['file']
    
    # Call the actual prediction function
    predicted_disease, confidence = preprocess_and_predict(file)

    if predicted_disease == "Prediction_Error":
        return jsonify({'success': False, 'error': 'Image processing or model inference failed on the server.'}), 500

    return jsonify({
        'success': True,
        'prediction': predicted_disease,
        'confidence': confidence
    })
    
# Log endpoint for the frontend dashboard
@app.route('/log', methods=['POST'])
def log_data():
    data = request.json
    # In a real app, you would save `data` (disease, lat, lon, cropType) to a database (e.g., Firestore)
    print(f"--- Data Logged ---: {data}")
    return jsonify({'success': True, 'message': 'Report logged successfully'}), 200


if __name__ == '__main__':
    # You must run this command in your Python environment: python app.py
    app.run(debug=True)
