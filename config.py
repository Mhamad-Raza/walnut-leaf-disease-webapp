"""Application configuration for Walnut Leaf Disease Detection."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

PROJECT_NAME = "Walnut Leaf Disease Detection"
MODEL_NAME = "SwinCBAM"
MODEL_VERSION = "1.0"
MODEL_PATH = BASE_DIR / "models" / "swin_cbam_224.pth"
HISTORY_PATH = BASE_DIR / "data" / "history.json"
UPLOAD_FOLDER = BASE_DIR / "static" / "uploads"

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB
INPUT_SIZE = 224

CLASS_NAMES = [
    "Eriophyes tristriatus",
    "Macrophomina phaseolina",
    "Stephanitis pyri",
    "Healthy",
]

RECOMMENDATIONS = {
    "Eriophyes tristriatus": (
        "Symptoms may indicate mite damage such as galls, blistering, or leaf deformation. "
        "Remove heavily affected leaves and consult an agricultural specialist for suitable mite management."
    ),
    "Macrophomina phaseolina": (
        "Symptoms may indicate fungal infection with necrotic lesions or dark tissue. Remove infected leaves, "
        "improve orchard sanitation, avoid water stress, and consult an agricultural specialist."
    ),
    "Stephanitis pyri": (
        "Symptoms may indicate lace bug damage such as chlorotic speckling and discoloration. Monitor the orchard, "
        "remove severely affected leaves, and consult an agricultural specialist for pest control."
    ),
    "Healthy": (
        "The leaf appears healthy. Continue regular monitoring and maintain good orchard management practices."
    ),
}

DATASET_INFO = {
    "original_images": "3,839",
    "augmented_images": "23,788",
    "region": "Hawraman–Halabja, Iraqi Kurdistan",
    "collection_period": "Summer 2025",
    "accuracy": "96.13%",
    "precision": "96.16%",
    "recall": "96.13%",
    "f1_score": "96.12%",
}
