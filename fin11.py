import pytesseract
from PIL import Image
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
import pickle
import re
import os

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
MODEL_PATH = 'nutri_model.keras'
PREPROCESSOR_PATH = 'preprocessors.pkl'

def improve_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 31, 2)
    
    cv2.imwrite('debug_vision.jpg', thresh)
    return thresh

def extract_with_verification(img_path):
    processed_img = improve_image(img_path)
    if processed_img is None:
        print("Error: Could not load image.")
        return None

    text = pytesseract.image_to_string(processed_img, config='--oem 3 --psm 6').lower()
    
    patterns = {
        'energy': r'(energy|kcal|calories).*?(\d+)',
        'sugar': r'(sugar|sugars|carbohydrate).*?(\d+[\.,]?\d*)',
        'sat_fat': r'(sat|saturated|fatty).*?(\d+[\.,]?\d*)',
        'sodium': r'(sodium|salt|sod).*?(\d+[\.,]?\d*)',
        'fiber': r'(fiber|fibre).*?(\d+[\.,]?\d*)',
        'protein': r'(protein|proteins).*?(\d+[\.,]?\d*)'
    }

    verified_data = {}
    print("\n--- AI DATA VERIFICATION ---")
    print("Check 'debug_vision.jpg' if values are wildly wrong.")
    
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        auto_val = 0.0
        if match:
            try:
                auto_val = float(match.group(2).replace(',', '.'))
            except: pass
        
        user_input = input(f"Detected {key}: [{auto_val}]. Press Enter to keep or type correct value: ")
        if user_input.strip() == "":
            verified_data[key] = auto_val
        else:
            verified_data[key] = float(user_input)
            
    return pd.DataFrame([verified_data])

def predict_grade():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
        print("Error: Model or Preprocessor files missing. Train the model first!")
        return

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(PREPROCESSOR_PATH, 'rb') as f:
        prep = pickle.load(f)
    scaler, le = prep['scaler'], prep['encoder']

    image_path = r"C:\Users\admin\Desktop\Coding\P,H,C\Kalpana 6.0\testing\sni.jpeg"
    
    if not os.path.exists(image_path):
        print(f"File not found: {image_path}")
        return

    features = extract_with_verification(image_path)
    
    X_scaled = scaler.transform(features)
    
    preds = model.predict(X_scaled, verbose=0)
    grade = le.inverse_transform(np.argmax(preds, axis=1))[0]
    
    print("\n" + "="*30)
    print(f"FINAL NUTRI-SCORE: {grade}")
    print("="*30)

if __name__ == "__main__":
    predict_grade()