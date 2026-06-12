"""Flask application for Walnut Leaf Disease Detection."""

from __future__ import annotations

import os
from pathlib import Path

from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.exceptions import RequestEntityTooLarge

from config import (
    CLASS_NAMES,
    DATASET_INFO,
    MAX_CONTENT_LENGTH,
    MODEL_NAME,
    MODEL_VERSION,
    RECOMMENDATIONS,
)
from model import load_model
from utils import (
    add_history_item,
    create_pdf_report,
    ensure_directories,
    get_history_item,
    get_recommendation,
    preprocess_image,
    read_history,
    save_uploaded_image,
)

ensure_directories()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "walnut-leaf-disease-dev-key")

model_manager = load_model()


@app.context_processor
def inject_globals():
    """Values available in all templates."""
    return {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "class_names": CLASS_NAMES,
    }


@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(_error):
    if request.path == "/predict":
        return jsonify({"success": False, "error": "Image is too large. Maximum upload size is 10MB."}), 413
    return render_template("error.html", message="Image is too large. Maximum upload size is 10MB."), 413


@app.errorhandler(404)
def page_not_found(_error):
    return render_template("error.html", message="The requested page was not found."), 404


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    """API endpoint for uploaded or camera-captured walnut leaf images."""
    try:
        if "image" not in request.files:
            return jsonify({"success": False, "error": "No image was provided."}), 400

        image_file = request.files["image"]
        image_path, image_url = save_uploaded_image(image_file)

        if not model_manager.available:
            return jsonify({"success": False, "error": model_manager.error_message, "image_url": image_url}), 503

        image_tensor = preprocess_image(image_path)
        predicted_class, confidence = model_manager.predict(image_tensor)
        recommendation = get_recommendation(predicted_class)

        history_item = add_history_item(
            filename=Path(image_path).name,
            image_url=image_url,
            predicted_class=predicted_class,
            confidence=confidence,
            recommendation=recommendation,
        )

        return jsonify(
            {
                "success": True,
                "predicted_class": predicted_class,
                "confidence": confidence,
                "recommendation": recommendation,
                "image_url": image_url,
                "history_id": history_item["id"],
            }
        )
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        return jsonify({"success": False, "error": str(exc)}), 503
    except Exception as exc:  # noqa: BLE001
        app.logger.exception("Prediction failed")
        return jsonify({"success": False, "error": f"Prediction failed: {exc}"}), 500


@app.get("/history")
def history():
    return render_template("history.html", history=read_history())


@app.get("/disease-info")
def disease_info():
    disease_details = [
        {
            "name": "Eriophyes tristriatus",
            "type": "Mite-related leaf damage",
            "symptoms": "Galls, blistering, leaf deformation, and abnormal leaf surface texture.",
            "management": RECOMMENDATIONS["Eriophyes tristriatus"],
        },
        {
            "name": "Macrophomina phaseolina",
            "type": "Fungal infection",
            "symptoms": "Necrotic lesions, dark tissue, yellowing, and stressed leaf appearance.",
            "management": RECOMMENDATIONS["Macrophomina phaseolina"],
        },
        {
            "name": "Stephanitis pyri",
            "type": "Lace bug pest damage",
            "symptoms": "Chlorotic speckling, discoloration, and visible feeding damage on leaf surfaces.",
            "management": RECOMMENDATIONS["Stephanitis pyri"],
        },
        {
            "name": "Healthy",
            "type": "Normal walnut leaf condition",
            "symptoms": "Green color, no major spotting, deformation, necrosis, or pest-related damage.",
            "management": RECOMMENDATIONS["Healthy"],
        },
    ]
    return render_template("disease_info.html", disease_details=disease_details)


@app.get("/recommendations")
def recommendations():
    return render_template("recommendations.html", recommendations=RECOMMENDATIONS)


@app.get("/about")
def about():
    return render_template("about.html", dataset_info=DATASET_INFO)


@app.get("/download-result/<history_id>")
def download_result(history_id: str):
    item = get_history_item(history_id)
    if item is None:
        return render_template("error.html", message="Prediction result was not found."), 404

    try:
        pdf_buffer = create_pdf_report(item)
        filename = f"walnut_prediction_{history_id[:8]}.pdf"
        return send_file(
            pdf_buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=filename,
        )
    except Exception:  # noqa: BLE001
        app.logger.exception("PDF generation failed")
        return render_template("print_report.html", item=item)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
