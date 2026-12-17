import json
import logging
import os
from pathlib import Path


def predict_image(image_path: Path) -> dict:
    """Run a configured Keras classifier; never synthesize a prediction."""
    model_path_value = os.environ.get("CANCER_MODEL_PATH", "").strip()
    labels_value = os.environ.get("CANCER_MODEL_LABELS", "").strip()
    suspicious_value = os.environ.get("CANCER_SUSPICIOUS_LABELS", "").strip()
    if not model_path_value or not labels_value:
        return not_configured()

    model_path = Path(model_path_value).expanduser().resolve()
    if not model_path.is_file():
        return not_configured("The configured model file was not found.")
    try:
        labels = json.loads(labels_value)
        suspicious_labels = json.loads(suspicious_value) if suspicious_value else None
    except json.JSONDecodeError:
        return not_configured("Model label configuration must be valid JSON.")
    if (
        not isinstance(labels, list)
        or not labels
        or any(not isinstance(label, str) or not label.strip() for label in labels)
        or len(set(labels)) != len(labels)
        or (
            suspicious_labels is not None
            and (
                not isinstance(suspicious_labels, list)
                or any(label not in labels for label in suspicious_labels)
            )
        )
    ):
        return not_configured("Model labels are not configured correctly.")

    try:
        import cv2
        import numpy as np
        from tensorflow.keras.models import load_model

        model = load_model(model_path, compile=False)
        image_size = int(os.environ.get("CANCER_MODEL_IMAGE_SIZE", "224"))
        if not 32 <= image_size <= 2048:
            return not_configured("Model image size must be between 32 and 2048 pixels.")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            return not_configured("The uploaded image could not be decoded for inference.")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA)
        batch = np.asarray(image, dtype=np.float32)[None, ...] / 255.0
        output = np.asarray(model.predict(batch, verbose=0)).reshape(-1)
        if (
            output.size != len(labels)
            or not np.isfinite(output).all()
            or (output < 0).any()
            or (output > 1).any()
            or abs(float(output.sum()) - 1.0) > 0.02
        ):
            return not_configured("The model output does not match configured probability labels.")
        best_index = int(output.argmax())
        prediction = labels[best_index]
        suspicious = prediction in suspicious_labels if suspicious_labels is not None else None
        return {
            "configured": True,
            "prediction": prediction,
            "confidence": float(output[best_index]),
            "suspicious": suspicious,
            "message": None if suspicious is not None else "Suspicious-pattern mapping is not configured.",
        }
    except Exception:
        logging.getLogger(__name__).exception("Cancer model inference failed")
        return not_configured("Model inference failed. Check server logs and model configuration.")


def not_configured(message="No compatible trained model is configured."):
    return {
        "configured": False,
        "prediction": None,
        "confidence": None,
        "suspicious": None,
        "message": message,
    }
