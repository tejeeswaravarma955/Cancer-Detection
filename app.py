import os
import secrets
import shutil
import sqlite3
import threading
import uuid
import webbrowser
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

from flask import (
    Flask,
    abort,
    flash,
    g,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

from cancer_model import predict_image


ROOT = Path(__file__).resolve().parent
INSTANCE_DIR = ROOT / "instance"
UPLOAD_DIR = INSTANCE_DIR / "private_uploads"
DATABASE = INSTANCE_DIR / "cancer_detection.sqlite3"
MAX_IMAGE_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
CANCER_TYPES = [
    "Brain Cancer",
    "Lung Cancer",
    "Blood Cancer",
    "Skin Cancer",
    "Liver Cancer",
    "Kidney Cancer",
]

EDUCATION = {
    "Brain Cancer": {
        "precautions": "Keep regular medical appointments and discuss new or persistent neurological symptoms with a clinician.",
        "lifestyle": "Prioritize sleep, balanced meals, physical activity as medically appropriate, and avoid tobacco.",
        "symptoms": "Seek medical advice for persistent headaches, seizures, vision or speech changes, weakness, or balance problems.",
    },
    "Lung Cancer": {
        "precautions": "Avoid tobacco smoke and discuss occupational or environmental exposure risks with a healthcare professional.",
        "lifestyle": "Avoid smoking and second-hand smoke; maintain a healthy activity routine and follow recommended screening advice.",
        "symptoms": "Discuss a persistent cough, coughing blood, chest pain, breathlessness, or unexplained weight loss with a clinician.",
    },
    "Blood Cancer": {
        "precautions": "Attend routine check-ups and seek medical guidance about persistent or unusual symptoms.",
        "lifestyle": "Support general health with sleep, balanced nutrition, activity, and avoidance of tobacco.",
        "symptoms": "Discuss persistent fatigue, unexplained bruising or bleeding, recurring infections, fever, or swollen lymph nodes.",
    },
    "Skin Cancer": {
        "precautions": "Use shade and protective clothing, and avoid indoor tanning and excessive UV exposure.",
        "lifestyle": "Use broad-spectrum sunscreen as directed and check your skin for changes over time.",
        "symptoms": "Ask a clinician to assess a changing, bleeding, irregular, or non-healing spot or mole.",
    },
    "Liver Cancer": {
        "precautions": "Ask a clinician about hepatitis prevention, vaccination, and screening if you have liver disease or other risk factors.",
        "lifestyle": "Avoid tobacco, limit alcohol, and discuss liver health and medicines with a healthcare professional.",
        "symptoms": "Discuss persistent abdominal swelling or pain, jaundice, appetite changes, or unexplained weight loss.",
    },
    "Kidney Cancer": {
        "precautions": "Discuss personal risk factors and persistent urinary or abdominal symptoms with a clinician.",
        "lifestyle": "Avoid tobacco, stay physically active, and seek professional advice on blood pressure and overall health.",
        "symptoms": "Seek medical advice for blood in urine, persistent side or back pain, a lump, or unexplained fever or weight loss.",
    },
}


def create_app(test_config=None):
    app = Flask(__name__, instance_path=str(INSTANCE_DIR))
    app.config.update(
        SECRET_KEY=os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32),
        DATABASE=str(DATABASE),
        UPLOAD_DIR=str(UPLOAD_DIR),
        MAX_CONTENT_LENGTH=MAX_IMAGE_BYTES + 512 * 1024,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_SECURE=os.environ.get("COOKIE_SECURE", "").lower() == "true",
    )
    if test_config:
        app.config.update(test_config)
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    Path(app.config["UPLOAD_DIR"]).mkdir(parents=True, exist_ok=True)

    def get_db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DATABASE"])
            g.db.row_factory = sqlite3.Row
            g.db.execute("PRAGMA foreign_keys = ON")
        return g.db

    @app.teardown_appcontext
    def close_db(_error=None):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    with app.app_context():
        db = get_db()
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                patient_code TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                age INTEGER NOT NULL,
                phone TEXT NOT NULL,
                address TEXT NOT NULL,
                gender TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                owner_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                image_name TEXT NOT NULL,
                selected_type TEXT NOT NULL,
                prediction TEXT,
                confidence REAL,
                suspicious INTEGER,
                model_configured INTEGER NOT NULL,
                model_message TEXT,
                created_at TEXT NOT NULL
            );
            """
        )
        db.commit()

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if "user_id" not in session:
                return redirect(url_for("login", next=request.path))
            return view(*args, **kwargs)

        return wrapped

    def verify_csrf():
        token = session.get("_csrf_token")
        submitted = request.form.get("_csrf_token", "")
        if not token or not secrets.compare_digest(token, submitted):
            abort(400, description="Form expired or invalid. Please try again.")

    def csrf_token():
        if "_csrf_token" not in session:
            session["_csrf_token"] = secrets.token_urlsafe(32)
        return session["_csrf_token"]

    app.jinja_env.globals["csrf_token"] = csrf_token
    app.jinja_env.globals["cancer_types"] = CANCER_TYPES

    @app.after_request
    def security_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(413)
    def request_too_large(_error):
        return (
            render_template(
                "error.html",
                message="The image is too large. Choose an image smaller than 8 MB.",
                back_url=url_for("dashboard" if "user_id" in session else "login"),
            ),
            413,
        )

    @app.route("/")
    def index():
        return redirect(url_for("dashboard" if "user_id" in session else "login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            verify_csrf()
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            if len(username) < 3 or len(username) > 80:
                flash("Username must be between 3 and 80 characters.", "error")
            elif len(password) < 12:
                flash("Use a password with at least 12 characters.", "error")
            else:
                db = get_db()
                try:
                    cursor = db.execute(
                        "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                        (username, generate_password_hash(password), utc_now()),
                    )
                    db.commit()
                    session.clear()
                    session["user_id"] = cursor.lastrowid
                    session["username"] = username
                    return redirect(url_for("dashboard"))
                except sqlite3.IntegrityError:
                    flash("That username is already in use.", "error")
        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            verify_csrf()
            username = request.form.get("username", "").strip()
            password = request.form.get("password", "")
            user = get_db().execute(
                "SELECT id, username, password_hash FROM users WHERE username = ?",
                (username,),
            ).fetchone()
            if user and check_password_hash(user["password_hash"], password):
                session.clear()
                session["user_id"] = user["id"]
                session["username"] = user["username"]
                target = request.args.get("next", "")
                if target.startswith("/") and not target.startswith("//"):
                    return redirect(target)
                return redirect(url_for("dashboard"))
            flash("Invalid username or password.", "error")
        return render_template("login.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        verify_csrf()
        session.clear()
        return redirect(url_for("login"))

    @app.route("/dashboard", methods=["GET", "POST"])
    @login_required
    def dashboard():
        if request.method == "POST":
            verify_csrf()
            values = {
                "name": request.form.get("name", "").strip(),
                "age": request.form.get("age", "").strip(),
                "phone": request.form.get("phone", "").strip(),
                "address": request.form.get("address", "").strip(),
                "gender": request.form.get("gender", "").strip(),
                "selected_type": request.form.get("cancer_type", "").strip(),
            }
            image = request.files.get("image")
            if not all(values.values()) or values["selected_type"] not in CANCER_TYPES:
                flash("Complete all patient and cancer type fields.", "error")
                return redirect(url_for("dashboard"))
            try:
                age = int(values["age"])
                if not 0 <= age <= 125:
                    raise ValueError
            except ValueError:
                flash("Enter a valid age between 0 and 125.", "error")
                return redirect(url_for("dashboard"))
            if not image or not image.filename:
                flash("Choose a JPG, JPEG, or PNG medical image.", "error")
                return redirect(url_for("dashboard"))
            safe_name = secure_filename(image.filename)
            extension = safe_name.rsplit(".", 1)[-1].lower() if "." in safe_name else ""
            if extension not in ALLOWED_EXTENSIONS:
                flash("Only JPG, JPEG, and PNG images are supported.", "error")
                return redirect(url_for("dashboard"))
            data = image.read(MAX_IMAGE_BYTES + 1)
            if not data or len(data) > MAX_IMAGE_BYTES:
                flash("Choose a non-empty image smaller than 8 MB.", "error")
                return redirect(url_for("dashboard"))
            try:
                from PIL import Image, UnidentifiedImageError
                from io import BytesIO

                with Image.open(BytesIO(data)) as checked_image:
                    if checked_image.format not in {"JPEG", "PNG"}:
                        raise ValueError("The file contents are not a supported image.")
                    if (extension in {"jpg", "jpeg"}) != (checked_image.format == "JPEG"):
                        raise ValueError("The file extension does not match the image format.")
                    if checked_image.width * checked_image.height > 40_000_000:
                        raise ValueError("The image dimensions are too large.")
                    checked_image.verify()
            except (ValueError, UnidentifiedImageError, OSError):
                flash("The selected file is not a valid JPG, JPEG, or PNG image.", "error")
                return redirect(url_for("dashboard"))

            stored_name = uuid.uuid4().hex + "." + extension
            stored_path = Path(app.config["UPLOAD_DIR"]) / stored_name
            stored_path.write_bytes(data)
            db = get_db()
            try:
                patient_code = "PT-" + datetime.now(timezone.utc).strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:8].upper()
                patient_cursor = db.execute(
                    """INSERT INTO patients
                    (owner_id, patient_code, name, age, phone, address, gender, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        session["user_id"], patient_code, values["name"], age,
                        values["phone"], values["address"], values["gender"], utc_now(),
                    ),
                )
                outcome = predict_image(stored_path)
                db.execute(
                    """INSERT INTO reports
                    (patient_id, owner_id, image_name, selected_type, prediction,
                     confidence, suspicious, model_configured, model_message, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        patient_cursor.lastrowid, session["user_id"], stored_name,
                        values["selected_type"], outcome["prediction"], outcome["confidence"],
                        None if outcome["suspicious"] is None else int(outcome["suspicious"]),
                        int(outcome["configured"]), outcome["message"], utc_now(),
                    ),
                )
                db.commit()
            except Exception:
                db.rollback()
                stored_path.unlink(missing_ok=True)
                app.logger.exception("Unable to save patient report")
                flash("The report could not be saved. Please try again.", "error")
                return redirect(url_for("dashboard"))
            return redirect(url_for("report", report_id=db.execute("SELECT last_insert_rowid()").fetchone()[0]))

        recent = get_db().execute(
            """SELECT r.id, r.selected_type, r.prediction, r.confidence, r.created_at,
                      p.patient_code, p.name
               FROM reports r JOIN patients p ON p.id = r.patient_id
               WHERE r.owner_id = ? ORDER BY r.id DESC LIMIT 5""",
            (session["user_id"],),
        ).fetchall()
        return render_template("dashboard.html", recent=recent)

    @app.route("/history")
    @login_required
    def history():
        reports = get_db().execute(
            """SELECT r.id, r.selected_type, r.prediction, r.confidence,
                      r.model_configured, r.created_at, p.patient_code, p.name
               FROM reports r JOIN patients p ON p.id = r.patient_id
               WHERE r.owner_id = ? ORDER BY r.id DESC""",
            (session["user_id"],),
        ).fetchall()
        counts = {
            row["selected_type"]: row["total"]
            for row in get_db().execute(
                """SELECT selected_type, COUNT(*) AS total FROM reports
                   WHERE owner_id = ? GROUP BY selected_type""",
                (session["user_id"],),
            )
        }
        chart_data = {
            "labels": CANCER_TYPES,
            "values": [counts.get(cancer_type, 0) for cancer_type in CANCER_TYPES],
        }
        return render_template("history.html", reports=reports, chart_data=chart_data)

    @app.route("/reports/<int:report_id>")
    @login_required
    def report(report_id):
        report_row = get_db().execute(
            """SELECT r.*, p.patient_code, p.name, p.age, p.phone, p.address, p.gender
               FROM reports r JOIN patients p ON p.id = r.patient_id
               WHERE r.id = ? AND r.owner_id = ?""",
            (report_id, session["user_id"]),
        ).fetchone()
        if not report_row:
            abort(404)
        return render_template(
            "report.html",
            report=report_row,
            education=EDUCATION[report_row["selected_type"]],
        )

    @app.route("/reports/<int:report_id>/image")
    @login_required
    def report_image(report_id):
        report_row = get_db().execute(
            "SELECT image_name FROM reports WHERE id = ? AND owner_id = ?",
            (report_id, session["user_id"]),
        ).fetchone()
        if not report_row:
            abort(404)
        path = Path(app.config["UPLOAD_DIR"]) / report_row["image_name"]
        if not path.is_file():
            abort(404)
        return send_file(path, mimetype="image/" + path.suffix[1:].replace("jpg", "jpeg"))

    @app.context_processor
    def inject_user():
        return {"current_username": session.get("username")}

    return app


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    url = "http://127.0.0.1:" + str(port)

    def open_local_app():
        brave_paths = [
            shutil.which("brave"),
            shutil.which("brave.exe"),
            os.path.join(os.environ.get("PROGRAMFILES", ""), "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
            os.path.join(os.environ.get("LOCALAPPDATA", ""), "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        ]
        brave = next((path for path in brave_paths if path and os.path.isfile(path)), None)
        opened = webbrowser.BackgroundBrowser(brave).open(url) if brave else False
        if not opened:
            webbrowser.open(url)

    threading.Timer(1.0, open_local_app).start()
    app.run(host="127.0.0.1", port=port, debug=False)
