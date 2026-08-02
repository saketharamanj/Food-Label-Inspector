# Food-Label-Inspector
A pipeline that turns a photo of a nutrition facts label into a personalized health assessment, combining OCR, a trained neural network grading model, and rule-based health-risk scoring.

How it works:
1) Model training (fin1) : Trains a small Keras neural network (Dense 64 → 32 → softmax) to predict a Nutri-Score-style grade (A–E) from six nutrients: energy, sugar, saturated fat, sodium, fiber, and protein.     Ground-truth grades are computed with a points-based formula (negative points for energy/sugar/fat/sodium, positive points for fiber/protein), and the trained model, scaler, and label encoder are saved for reuse.
2) Label extraction & prediction (fin11.py) : Loads a nutrition label image, preprocesses it with OpenCV (grayscale, upscaling, adaptive thresholding), and runs Tesseract OCR to pull out text. Regex patterns extract candidate values for each nutrient, the user is prompted to confirm or correct each one in the terminal, and the verified values are fed through the saved model to predict a grade.
3) Personalized GUI app (finale3) : A Tkinter desktop app ("AI Personalized Nutrition Analyzer") that ties everything together:
  -Health profile quiz : captures conditions (diabetes, hypertension, high cholesterol, GERD, PCOS), nutrients to limit, and a primary goal (weight loss, blood sugar control, heart health, etc.)
  -Label scan & verification : same OCR + regex extraction as above, with a popup to confirm detected values
  -Personalized scoring : starts at 100 points and deducts based on the user's specific conditions (e.g., high sugar flagged as a diabetes risk, high sodium flagged for hypertension), producing a score, letter grade, and a list of flagged issues
  -Visualizations : a color-coded bar chart of nutrient risk levels and a schematic "body risk map" highlighting heart, liver, pancreas, and kidney risk based on the scanned nutrients

Tech stack: Python, TensorFlow/Keras, scikit-learn, Tesseract OCR (pytesseract), OpenCV, Tkinter, pandas, Matplotlib
