import os
import sqlite3
import uuid
import logging

from flask import Flask, flash, redirect, render_template, request, session, url_for
from PIL import Image
from werkzeug.security import check_password_hash, generate_password_hash

from src.config import PROJECT_ROOT, UPLOAD_DIR
from src.helpers import preprocess_image, save_segmentation_overlay
from src.modeling.inference import CLASS_NAMES
from src.tracing import (
    configure_tracing,
    traced_flair_segmentation,
    traced_modality_prediction,
    traced_prediction,
)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-change-this-secret")
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
os.makedirs(UPLOAD_DIR, exist_ok=True)
DATABASE_PATH = os.environ.get("DATABASE_PATH", os.path.join(PROJECT_ROOT, "database.db"))
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}


def get_db_connection():
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    with get_db_connection() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS users ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "username TEXT NOT NULL UNIQUE, password TEXT NOT NULL)"
        )


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


initialize_database()
configure_tracing()


@app.route("/")
def home():
    return redirect(url_for("predict" if "user_id" in session else "login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        with get_db_connection() as conn:
            user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
            if user:
                stored = user["password"]
                valid = check_password_hash(stored, password) if stored.startswith("scrypt:") or stored.startswith("pbkdf2:") else stored == password
                if valid:
                    if stored == password:  # upgrade accounts created by the old plaintext implementation
                        conn.execute("UPDATE users SET password = ? WHERE id = ?", (generate_password_hash(password), user["id"]))
                    session.clear()
                    session["user_id"] = user["id"]
                    session["username"] = user["username"]
                    return redirect(url_for("predict"))
        return render_template("login.html", error="Wrong username or password")
    return render_template("login.html")


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        if not username or len(username) > 80 or len(password) < 8:
            return render_template("signup.html", error="Enter a username and a password of at least 8 characters.")
        try:
            with get_db_connection() as conn:
                if conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone():
                    return render_template("signup.html", error="That username is already registered.")
                conn.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                             (username, generate_password_hash(password)))
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            return render_template("signup.html", error="That username is already registered.")
    return render_template("signup.html")


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user_id" not in session:
        return redirect(url_for("login"))
    context = {"username": session.get("username")}
    if request.method == "POST":
        file = request.files.get("image")
        pipeline = request.form.get("pipeline", "cnn")
        if not file or not file.filename:
            context["error"] = "Choose an image file first."
            return render_template("predict.html", **context)
        if not allowed_file(file.filename):
            context["error"] = "Use a PNG, JPEG, BMP, or TIFF image."
            return render_template("predict.html", **context)

        extension = file.filename.rsplit(".", 1)[1].lower()
        stored_name = f"{uuid.uuid4().hex}.{extension}"
        filepath = os.path.join(UPLOAD_DIR, stored_name)
        file.save(filepath)
        try:
            context["uploaded_image"] = stored_name
            modality, _modality_score = traced_modality_prediction(filepath)
            context["modality_result"] = modality
            if pipeline == "segmentation_flair":
                if modality != "MRI":
                    context["error"] = (
                        "The modality model did not confidently identify MRI; "
                        "segmentation was stopped. Use a confirmed FLAIR MRI image."
                    )
                elif request.form.get("confirm_flair") != "yes":
                    context["error"] = "Segmentation is only enabled for a single MRI FLAIR slice. Confirm the sequence or choose a classifier."
                else:
                    with Image.open(filepath) as image:
                        original = image.convert("RGB")
                    mask = traced_flair_segmentation(original)
                    overlay_name = f"{uuid.uuid4().hex}_mask.jpg"
                    save_segmentation_overlay(
                        filepath,
                        mask,
                        os.path.join(UPLOAD_DIR, overlay_name),
                    )
                    context.update(
                        result="Experimental tumor mask generated",
                        result_class="status-danger",
                        output_overlay=overlay_name,
                        output_label="Pretrained model mask overlay",
                        mode_note="Research preview only. This model expects one FLAIR MRI slice and has not been validated on this image or dataset.",
                    )
            else:
                image = preprocess_image(filepath)
                pred, confidence = traced_prediction(image, pipeline=pipeline)
                result_label = CLASS_NAMES[pred] if 0 <= pred < len(CLASS_NAMES) else f"Class {pred}"
                context.update(
                    result=result_label,
                    confidence=f"{confidence * 100:.2f}%",
                    result_class="status-safe" if result_label.lower() == "healthy" else "status-danger",
                    mode_note="Research demo only. This image-level classifier is not a medical diagnosis; its score is not clinical certainty.",
                )
        except Exception as exc:
            app.logger.exception("Image inference failed")
            context["error"] = f"Could not analyze this image ({type(exc).__name__})."
        return render_template("predict.html", **context)
    return render_template("predict.html", **context)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
