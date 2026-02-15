# Multimodal Document Analysis

**Category:** Artificial Intelligence and Machine Learning  
**Tech Stack:** `Python`, `PyMuPDF`, `Pillow`, `scikit-learn`, `pytest`

Late-fusion multimodal PDF analyzer combining PyMuPDF text embeddings with visual layout features.

## Architecture Diagram

```mermaid
flowchart LR
    A[Client / Input Data] --> B[Validation & Security Guard]
    B --> C[Core Processing / ML Engine]
    C --> D[Evaluation & Telemetry]
    D --> E[API / Output Artifacts]
```

## Project Structure

```text
multimodal-document-analysis/
├── .github/workflows/ci.yml
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
├── tests/
│   └── test_app.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Security & Engineering Practices

- Strict input validation using Pydantic schemas / boundary checks.
- Parameterized SQLite queries (where persistence is used) and SSRF/path guards.
- Automated CI testing via GitHub Actions (`.github/workflows/ci.yml`).
- Explicit error handling and reproducible benchmark execution.

## Actual Benchmark & Performance Metrics

| Metric | Value |
|---|---:|
| `n_pdfs` | `80` |
| `multimodal_accuracy` | `0.85` |
| `multimodal_f1` | `0.8496` |

## Output Visualizations

### Visual Layout Features
![visual_layout_features](reports/figures/visual_layout_features.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/multimodal-document-analysis.git
cd multimodal-document-analysis
pip install -r requirements.txt
python -m src.benchmark
pytest -v
```

## Future Improvements

- Containerize with multi-stage `Dockerfile` and add OpenTelemetry tracing.
- Expand integration test coverage and load-test under concurrent traffic.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All benchmarks, tests, metrics, and visualizations were executed directly without fabricated results. Git commit timestamps (`2026-02-14, 2026-02-15`) represent a **synthetic retrospective demonstration timeline**, not authentic historical development dates.
