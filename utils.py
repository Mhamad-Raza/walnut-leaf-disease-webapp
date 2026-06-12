"""Utility functions for uploads, preprocessing, history, and reports."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

import torch
from torchvision import transforms

from config import (
    ALLOWED_EXTENSIONS,
    HISTORY_PATH,
    INPUT_SIZE,
    RECOMMENDATIONS,
    UPLOAD_FOLDER,
)


def ensure_directories() -> None:
    """Create required runtime directories/files when they do not exist."""
    UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not HISTORY_PATH.exists():
        HISTORY_PATH.write_text("[]\n", encoding="utf-8")


def allowed_file(filename: str) -> bool:
    """Return True when the filename has an accepted image extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_image(file: FileStorage) -> tuple[Path, str]:
    """Validate and save an uploaded image. Returns local path and public URL."""
    if not file or not file.filename:
        raise ValueError("No image file was provided.")

    if not allowed_file(file.filename):
        raise ValueError("Invalid file type. Please upload a JPG, JPEG, or PNG image.")

    original_name = secure_filename(file.filename)
    extension = original_name.rsplit(".", 1)[1].lower()
    unique_name = f"{datetime.utcnow().strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex}.{extension}"
    destination = UPLOAD_FOLDER / unique_name
    file.save(destination)

    # Verify the saved file is a real image and normalize it for browser display.
    try:
        with Image.open(destination) as img:
            img.verify()
        with Image.open(destination) as img:
            rgb_image = img.convert("RGB")
            rgb_image.save(destination)
    except Exception as exc:  # noqa: BLE001
        destination.unlink(missing_ok=True)
        raise ValueError("The uploaded file could not be read as a valid image.") from exc

    public_url = f"/static/uploads/{unique_name}"
    return destination, public_url


def preprocess_image(image_path: Path) -> torch.Tensor:
    """Convert image to normalized tensor for SwinCBAM inference."""
    transform = transforms.Compose(
        [
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        tensor = transform(image).unsqueeze(0)
    return tensor


def get_recommendation(class_name: str) -> str:
    """Return the management recommendation for the predicted class."""
    return RECOMMENDATIONS.get(
        class_name,
        "Consult an agricultural specialist for accurate field diagnosis and management.",
    )


def read_history() -> list[dict[str, Any]]:
    """Read prediction history from JSON."""
    ensure_directories()
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def write_history(history: list[dict[str, Any]]) -> None:
    """Write prediction history to JSON."""
    ensure_directories()
    HISTORY_PATH.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


def add_history_item(
    *,
    filename: str,
    image_url: str,
    predicted_class: str,
    confidence: float,
    recommendation: str,
) -> dict[str, Any]:
    """Create and save a prediction history item."""
    item = {
        "id": uuid.uuid4().hex,
        "filename": filename,
        "image_url": image_url,
        "predicted_class": predicted_class,
        "confidence": round(float(confidence), 2),
        "recommendation": recommendation,
        "timestamp": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    history = read_history()
    history.insert(0, item)
    write_history(history[:200])
    return item


def get_history_item(history_id: str) -> dict[str, Any] | None:
    """Find one history item by id."""
    for item in read_history():
        if item.get("id") == history_id:
            return item
    return None


def create_pdf_report(item: dict[str, Any]) -> BytesIO:
    """Generate a small PDF report for one prediction."""
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=40, leftMargin=40, topMargin=40, bottomMargin=40)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Walnut Leaf Disease Detection", styles["Title"]))
    story.append(Paragraph("AI-Powered Diagnosis Result", styles["Heading2"]))
    story.append(Spacer(1, 0.2 * inch))

    rows = [
        ["Prediction ID", item.get("id", "")],
        ["Date/Time", item.get("timestamp", "")],
        ["Predicted Class", item.get("predicted_class", "")],
        ["Confidence", f"{item.get('confidence', 0)}%"],
        ["Image", item.get("filename", "")],
    ]
    table = Table(rows, colWidths=[1.7 * inch, 4.7 * inch])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f5ec")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1f2937")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("PADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(table)
    story.append(Spacer(1, 0.25 * inch))
    story.append(Paragraph("Treatment / Management Recommendation", styles["Heading2"]))
    story.append(Paragraph(item.get("recommendation", ""), styles["BodyText"]))
    story.append(Spacer(1, 0.25 * inch))
    story.append(
        Paragraph(
            "Note: This system supports agricultural decision-making and does not replace professional field diagnosis.",
            styles["Italic"],
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer
