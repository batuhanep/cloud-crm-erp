# CloudCRM-ERP

![CloudCRM-ERP Live UI](docs/demo.jpg)

CloudCRM-ERP is a multi-cloud application that links customer support tickets (CRM) with relational order and inventory data (ERP). It automatically classifies and prioritizes incoming requests, stores attachments in cloud object storage, tracks live KPIs, and compares a lightweight classical ML baseline side-by-side against a QLoRA fine-tuned `Qwen2.5-3B` model running on CPU (no GPU required).

## Architecture

```text
[GitHub Repo] --(git push)--> [GitHub Actions CI/CD]
                                    | pytest + Docker build
                                    v
                              [GHCR Registry]
                                    |
                                    v
                        [Azure Container Apps]
                    (4 vCPU / 8 GiB RAM | Scale-to-Zero)
                    (FastAPI + Baseline + Qwen2.5-3B GGUF)
                       |                |                |
         DATABASE_URL  |  CONN_STRING   |   HTTPS stream |
                       v                v                v
          [Supabase PostgreSQL] [Azure Blob Storage] [Hugging Face Hub]
          (customers / orders / (ticket attachments) (4-bit GGUF model)
           tickets)
```

- **CRM + ERP Schema:** Three normalized PostgreSQL tables (`customers`, `orders`, `tickets`) with foreign key links and synthetic seed orders (no PII).
- **Lazy LLM Loading:** The quantized `Qwen2.5-3B` GGUF model is streamed from Hugging Face Hub on demand (`Preload Qwen2.5-3B` or first request) so container startup and `/health` checks stay fast.
- **Scale-to-Zero:** Configured with `Min replicas: 0` and `Max replicas: 1` on Azure Container Apps to minimize idle cost.

## Hybrid AI Comparison

Both models are trained on the public English Bitext customer support dataset (`bitext/Bitext-customer-support-llm-chatbot-training-dataset`, 26,872 rows, 11 categories, 27 intents).

| Model | Artifact Size | Test Setup | Accuracy / Quality | Latency (CPU) | Capabilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Dummy (Majority) | - | 5,375 stratified test rows | Category: 22.27%, Intent: 3.72% | < 0.1 ms | Trivial reference floor |
| TF-IDF + Logistic Regression | 2.88 MB | 5,375 stratified test rows (80/20 split) | Category: 99.85% (Macro-F1: 99.88%), Intent: 99.57% (Macro-F1: 99.57%) | ~0.49 ms avg offline (~10-22 ms live HTTP) | Fast routing + top contributing keywords |
| QLoRA Fine-Tuned `Qwen2.5-3B` (`Q4_K_M` GGUF) | 1.93 GB | 30 held-out examples (LoRA adapter training) | 100% format, category, intent on 30-row eval; stronger semantic handling on ambiguous queries | ~6-11 s live on 4 vCPU | `[CATEGORY \| INTENT]` tagging + tailored reply draft |

Related Hugging Face repositories:
- LoRA Adapter: https://huggingface.co/batuhan96/crm-destek-qwen25-3b-lora
- Quantized GGUF (`Q4_K_M`): https://huggingface.co/batuhan96/crm-destek-qwen25-3b-gguf

Note: On Bitext's clean, template-like support queries, TF-IDF + Logistic Regression achieves very high accuracy at a fraction of the compute cost. The fine-tuned LLM adds value when generating tailored customer responses and interpreting ambiguous messages that lack obvious keywords.

## Tech Stack

- **Backend & UI:** FastAPI, SQLAlchemy 2.x, Jinja2, Tailwind CSS, Chart.js
- **ML & LLM:** Scikit-learn (`Pipeline`, TF-IDF, Logistic Regression), `llama-cpp-python` (CPU GGUF inference)
- **Cloud & DevOps:** Docker, GitHub Actions (`pytest` + GHCR build/push), Azure Container Apps, Azure Blob Storage, Supabase PostgreSQL, Hugging Face Hub

## Run Locally

By default, the app uses local SQLite (`local_dev.db`) and local disk (`./uploads`) when cloud environment variables are unset.

```bash
pip install -r requirements.txt
python3 scripts/train_baseline.py   # Optional: regenerates models/baseline_model.joblib
uvicorn app.main:app --reload       # Open http://127.0.0.1:8000
pytest -v                           # Run automated tests
```

## Environment Variables

See `.env.example` for the full list:

| Variable | Purpose |
| :--- | :--- |
| `DATABASE_URL` | PostgreSQL connection URI (defaults to local SQLite if unset) |
| `AZURE_STORAGE_CONNECTION_STRING` | Azure Blob Storage connection string (defaults to local disk if unset) |
| `AZURE_STORAGE_CONTAINER` | Target Blob container name (default: `ticket-attachments`) |
| `HF_GGUF_REPO_ID` | Hugging Face repo hosting the GGUF model |
| `HF_GGUF_FILENAME` | Quantized GGUF filename inside the repo |
| `LLM_N_THREADS` | CPU threads for `llama-cpp-python` (default: `4`) |

## Repository Structure

```text
app/                FastAPI routes, ORM models, storage helper, ML & LLM services, HTML UI
docs/               Demo UI screenshot
scripts/            Baseline training script and Colab LoRA-to-GGUF conversion notebook
sql/                PostgreSQL schema and synthetic ERP/CRM seed data
models/             Trained lightweight baseline artifact (baseline_model.joblib)
reports/            Baseline evaluation metrics JSON and comparison chart
tests/              Automated pytest suite
.github/workflows/  CI/CD pipeline (test, Docker build, push to GHCR)
Dockerfile          Container definition for Azure Container Apps
```
