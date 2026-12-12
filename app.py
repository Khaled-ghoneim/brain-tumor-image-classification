"""Flask page for uploading one scan and displaying staged predictions."""

import os
import uuid

from flask import Flask, render_template, request
from PIL import Image, UnidentifiedImageError

from src.config import UPLOAD_DIR
from src.pipeline import predict_pipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}


@app.route("/", methods=["GET", "POST"])
def home():
    context = {}

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if not uploaded_file or not uploaded_file.filename:
            context["error"] = "Choose an image file first."
            return render_template("predict.html", **context)

        extension = uploaded_file.filename.rsplit(".", 1)[-1].lower()
        if "." not in uploaded_file.filename or extension not in ALLOWED_EXTENSIONS:
            context["error"] = "Choose a PNG, JPEG, BMP, or TIFF image."
            return render_template("predict.html", **context)

        stored_name = f"{uuid.uuid4().hex}.{extension}"
        image_path = UPLOAD_DIR / stored_name
        uploaded_file.save(image_path)
        context["uploaded_image"] = stored_name

        try:
            with Image.open(image_path) as image:
                image.load()
                context["stages"] = predict_pipeline(image)
        except FileNotFoundError:
            app.logger.exception("Required file is missing")
            context["error"] = (
                "A pipeline model is missing. Train each task and promote its "
                "selected MLflow run before making predictions."
            )
        except (UnidentifiedImageError, OSError, ValueError) as error:
            context["error"] = f"Could not read this image ({type(error).__name__})."
        except Exception as error:
            app.logger.exception("Prediction failed")
            context["error"] = "The prediction stopped unexpectedly. Check the app log for details."

    return render_template("predict.html", **context)


@app.errorhandler(413)
def upload_too_large(_error):
    return render_template(
        "predict.html",
        error="That image exceeds the 12 MB upload limit. Choose a smaller image.",
    ), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=False,
    )
