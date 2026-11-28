import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app import app, load_models

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
load_models()

handler = app
