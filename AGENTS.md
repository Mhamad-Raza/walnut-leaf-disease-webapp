# AGENTS.md

Project rules for contributors and AI coding agents.

## Core Rules

- Do not fake predictions.
- Keep class names unchanged.
- Keep class order unchanged:

```python
[
    "Eriophyes tristriatus",
    "Macrophomina phaseolina",
    "Stephanitis pyri",
    "Healthy"
]
```

- Keep the UI professional, calm, academic, and similar to the green dashboard reference.
- Do not use React; this project uses Flask templates, CSS, and JavaScript.
- Use JSON history storage for simplicity; do not add a database unless specifically requested.
- Validate uploaded images and never execute uploaded files.
- Keep `models/swin_cbam_224.pth` as the expected model path.
- If model architecture is missing, return a clear error and do not return random predictions.

## Run Commands

```bash
pip install -r requirements.txt
python app.py
gunicorn app:app
```

## Development Notes

- Model loading should happen once at Flask startup.
- Inference must use `model.eval()` and `torch.no_grad()`.
- Preprocessing uses RGB conversion, 224x224 resize, tensor conversion, and ImageNet normalization unless the training pipeline provides different normalization.
- Keep recommendations safe and non-guaranteed. The app supports agricultural decision-making but does not replace professional field diagnosis.
