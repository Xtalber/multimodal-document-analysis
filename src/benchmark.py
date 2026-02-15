"""Benchmark multimodal PDF classification on SQuAD-rendered multi-page PDFs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from src.analyzer import extract_pdf_multimodal_features

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json"


def _render_pdf(path: Path, title: str, text: str, include_banner: bool):
    c = canvas.Canvas(str(path), pagesize=letter)
    if include_banner:
        c.setFillColorRGB(0.15, 0.35, 0.75)
        c.rect(40, 720, 520, 30, fill=1)
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica-Bold", 12)
    c.drawString(45, 690, title[:70])
    c.setFont("Helvetica", 9.5)
    y = 665
    for i in range(0, min(len(text), 1800), 90):
        c.drawString(45, y, text[i:i+90])
        y -= 14
    c.save()


def run_benchmark(root: Path):
    data_dir = root / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)
    jpath = data_dir / "squad_dev.json"
    if not jpath.exists():
        r = requests.get(URL, timeout=60)
        r.raise_for_status()
        jpath.write_bytes(r.content)
    squad = json.loads(jpath.read_text(encoding="utf-8"))

    pdf_dir = data_dir / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    texts, vis_feats, labels = [], [], []
    for idx, art in enumerate(squad["data"][:40]):
        for p_idx, p in enumerate(art["paragraphs"][:2]):
            label = idx % 2
            pdf_path = pdf_dir / f"doc_{idx}_{p_idx}.pdf"
            if not pdf_path.exists():
                _render_pdf(pdf_path, art["title"], p["context"], include_banner=(label == 1))
            t, v = extract_pdf_multimodal_features(pdf_path)
            texts.append(t)
            vis_feats.append(v)
            labels.append(label)

    X_vis = np.vstack(vis_feats)
    idx_all = np.arange(len(labels))
    tr_idx, te_idx = train_test_split(idx_all, test_size=0.25, random_state=42, stratify=labels)
    vec = TfidfVectorizer(max_features=1500, stop_words="english")
    X_txt_tr = vec.fit_transform([texts[i] for i in tr_idx]).toarray()
    X_txt_te = vec.transform([texts[i] for i in te_idx]).toarray()

    X_tr = np.hstack([X_txt_tr, X_vis[tr_idx]])
    X_te = np.hstack([X_txt_te, X_vis[te_idx]])
    y_tr = np.array([labels[i] for i in tr_idx])
    y_te = np.array([labels[i] for i in te_idx])

    clf = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
    preds = clf.predict(X_te)
    metrics = {
        "n_pdfs": len(labels),
        "multimodal_accuracy": round(float(accuracy_score(y_te, preds)), 4),
        "multimodal_f1": round(float(f1_score(y_te, preds, average="weighted")), 4),
    }

    (root / "reports" / "figures").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(X_vis[:, 0], X_vis[:, 2], c=labels, cmap="coolwarm", alpha=0.8)
    ax.set_xlabel("Mean Page Luminance")
    ax.set_ylabel("Ink / Banner Density")
    ax.set_title("Visual Layout Feature Separation")
    fig.tight_layout()
    fig.savefig(root / "reports" / "figures" / "visual_layout_features.png", dpi=150)
    plt.close(fig)
    (root / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run_benchmark(Path(__file__).resolve().parent.parent)
