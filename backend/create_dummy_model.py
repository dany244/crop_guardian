# create_dummy_model.py

import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten

# Define the path where the dummy model should be saved (the same path used in app.py)
MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')
MODEL_FILENAME = 'plant_disease_model.h5'
SAVE_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)

# 1. Define a very simple sequential model 
# (Input shape must match the 224x224x3 expected by your app.py)
model = Sequential([
    Flatten(input_shape=(224, 224, 3)),
    Dense(128, activation='relu'),
    Dense(38, activation='softmax')  # 38 classes, matching PlantVillage
])

# 2. Compile (Required before saving)
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. Save the model to the target location
try:
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        
    model.save(SAVE_PATH)
    print(f"✅ Success! Dummy model saved to: {SAVE_PATH}")
    print("The backend should now load this file without error.")
except Exception as e:
    print(f"❌ Error during model creation: {e}")