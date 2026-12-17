# AI-Based Cancer Detection System

A locally run Flask application for patient registration, private medical-image uploads, report history, and optional inference using a real TensorFlow/Keras image classifier. It does not create simulated predictions: without a compatible model and label configuration, reports clearly state that the AI model is not configured.

## Requirements

- Python 3.10 or newer
- A trained TensorFlow/Keras model is optional for the application, but required to produce model predictions.
- A trained model should accept RGB images resized to a square input (224 x 224 by default), normalized to `[0, 1]`, and return one probability per configured label.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:FLASK_SECRET_KEY = [guid]::NewGuid().ToString()
python app.py
```

Open `http://127.0.0.1:5000` and create an account. Accounts only access records created by that account. The SQLite database and uploaded images are stored under the local `instance/` folder.

## Configure a trained model

Set environment variables before starting the application:

```powershell
$env:CANCER_MODEL_PATH = "C:\models\cancer_classifier.keras"
$env:CANCER_MODEL_LABELS = '["Brain Cancer","Lung Cancer","Blood Cancer","Skin Cancer","Liver Cancer","Kidney Cancer","No Finding"]'
$env:CANCER_SUSPICIOUS_LABELS = '["Brain Cancer","Lung Cancer","Blood Cancer","Skin Cancer","Liver Cancer","Kidney Cancer"]'
$env:CANCER_MODEL_IMAGE_SIZE = "224"
```

Only configure labels and suspicious mappings that accurately describe the model's training classes and output. The classifier must emit normalized class probabilities in the same order as `CANCER_MODEL_LABELS`. The app does not train a model or include a dataset; do not treat output as a diagnosis, screening result, or substitute for clinical evaluation. Model confidence is not a medical certainty or diagnostic threshold.

## Privacy and deployment

Use a unique, secret `FLASK_SECRET_KEY`; enable HTTPS and set `COOKIE_SECURE=true` when deployed over HTTPS. Restrict account creation and hosting to authorized staff before using real patient data. Local account authentication and per-account report checks are provided, but this project has not undergone clinical, privacy, or security certification. Store the `instance/` directory securely, make protected backups, and do not commit it.

## Notes

- Accepted upload formats: JPG, JPEG, and PNG; maximum image size: 8 MB.
- Medical image files are stored outside Flask's public static directory and served only after an ownership check.
- Risk and next-step messaging is educational. The app does not recommend medication or treatment.
- This tool is not a medical device and cannot diagnose cancer.
