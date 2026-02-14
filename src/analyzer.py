"""Late-fusion multimodal PDF analyzer (PyMuPDF text + rendered page visual layout features)."""
from pathlib import Path
import fitz
import numpy as np
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def extract_pdf_multimodal_features(pdf_path: Path) -> tuple[str, np.ndarray]:
    with fitz.open(pdf_path) as doc:
        text = " ".join(page.get_text() for page in doc)
        page = doc[0]
        pix = page.get_pixmap(dpi=72)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("L").resize((32, 32))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        visual_stats = np.array([
            float(arr.mean()),
            float(arr.std()),
            float((arr < 0.85).mean()),  # ink density
            float(len(doc)),
        ], dtype=np.float32)
    return text, visual_stats
