import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from app import create_app
from cancer_model import predict_image


class CancerAppTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.app = create_app(
            {
                "TESTING": True,
                "SECRET_KEY": "test-key",
                "DATABASE": str(root / "test.sqlite3"),
                "UPLOAD_DIR": str(root / "uploads"),
            }
        )
        self.client = self.app.test_client()

    def tearDown(self):
        self.temp_dir.cleanup()

    def csrf_token(self, client):
        client.get("/register")
        with client.session_transaction() as session:
            return session["_csrf_token"]

    def register(self, client, username):
        token = self.csrf_token(client)
        return client.post(
            "/register",
            data={
                "_csrf_token": token,
                "username": username,
                "password": "a-long-test-password",
            },
            follow_redirects=True,
        )

    def png_bytes(self):
        image = Image.new("RGB", (16, 16), color=(20, 130, 170))
        content = BytesIO()
        image.save(content, format="PNG")
        return content.getvalue()

    def create_report(self):
        token = self.csrf_token(self.client)
        with patch.dict(os.environ, {"CANCER_MODEL_PATH": "", "CANCER_MODEL_LABELS": ""}):
            return self.client.post(
                "/dashboard",
                data={
                    "_csrf_token": token,
                    "name": "Test Patient",
                    "age": "42",
                    "phone": "555-0101",
                    "address": "Test address",
                    "gender": "Prefer not to say",
                    "cancer_type": "Brain Cancer",
                    "image": (BytesIO(self.png_bytes()), "scan.png"),
                },
                content_type="multipart/form-data",
                follow_redirects=True,
            )

    def test_registration_upload_history_and_unconfigured_model(self):
        response = self.register(self.client, "clinician")
        self.assertIn(b"Patient registration", response.data)

        report_response = self.create_report()
        self.assertEqual(report_response.status_code, 200)
        self.assertIn(b"AI model is not configured", report_response.data)
        self.assertIn(b"Not available", report_response.data)

        history_response = self.client.get("/history")
        self.assertIn(b"Test Patient", history_response.data)
        self.assertIn(b"Assessments by selected cancer type", history_response.data)

    def test_patient_report_is_private_to_account(self):
        self.register(self.client, "clinician")
        report_response = self.create_report()
        self.assertEqual(report_response.status_code, 200)

        other_client = self.app.test_client()
        self.register(other_client, "another-clinician")
        self.assertEqual(other_client.get("/reports/1").status_code, 404)
        self.assertEqual(other_client.get("/reports/1/image").status_code, 404)

    def test_upload_requires_csrf_token(self):
        self.register(self.client, "clinician")
        response = self.client.post("/logout")
        self.assertEqual(response.status_code, 400)

    def test_model_without_configuration_has_no_prediction_or_confidence(self):
        with patch.dict(os.environ, {"CANCER_MODEL_PATH": "", "CANCER_MODEL_LABELS": ""}):
            outcome = predict_image(Path("unused.png"))
        self.assertFalse(outcome["configured"])
        self.assertIsNone(outcome["prediction"])
        self.assertIsNone(outcome["confidence"])
        self.assertIsNone(outcome["suspicious"])


if __name__ == "__main__":
    unittest.main()
