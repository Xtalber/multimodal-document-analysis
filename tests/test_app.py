"""Unit tests for Multimodal Document Analysis."""
from pathlib import Path
from reportlab.pdfgen import canvas
from src.analyzer import extract_pdf_multimodal_features


def test_pdf_feature_extraction(tmp_path: Path):
    pdf = tmp_path / "sample.pdf"
    c = canvas.Canvas(str(pdf))
    c.drawString(72, 720, "Multimodal document test with embedded text.")
    c.save()
    text, vis = extract_pdf_multimodal_features(pdf)
    assert "Multimodal document test" in text
    assert vis.shape == (4,)
