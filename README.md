# CloudCRM-ERP

![CloudCRM-ERP UI](docs/demo.jpg)

A multi-cloud prototype that connects customer support tickets (CRM) with relational order and inventory data (ERP). Incoming support messages are classified, prioritized, linked to orders, and tracked on a live KPI dashboard.

To see the trade-off between classical ML and small LLMs in a low-cost cloud setup, the app runs two models side-by-side on CPU:
- A lightweight **TF-IDF + Logistic Regression** baseline trained on 26,872 Bitext customer support records.
- A **Qwen2.5-3B** model fine-tuned with QLoRA and quantized to 4-bit GGUF (`Q4_K_M`, 1.93 GB), loaded lazily on demand via `llama-cpp-python` without a GPU.

## Model Comparison

Both models use `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (11 categories, 27 intents):

| Model | Size | Test Performance | CPU Latency |
| :--- | :--- | :--- | :--- |
| Dummy (majority) | - | Category 22.27%, Intent 3.72% (5,375 rows) | < 0.1 ms |
| TF-IDF + Logistic Regression | 2.88 MB | Category 99.85% (Macro-F1 99.88%), Intent 99.57% (5,375 rows) | ~10-22 ms live (~0.49 ms offline) |
| QLoRA `Qwen2.5-3B` (4-bit GGUF) | 1.93 GB | 100% format/category/intent on 30-row eval; drafts replies | ~6-11 s on 4 vCPU |

On clean, keyword-heavy queries, TF-IDF + Logistic Regression is accurate and much faster. The fine-tuned LLM is mainly useful for ambiguous queries and generating tailored customer replies.

Model artifacts on Hugging Face:
- LoRA adapter: https://huggingface.co/batuhan96/crm-destek-qwen25-3b-lora
- 4-bit GGUF: https://huggingface.co/batuhan96/crm-destek-qwen25-3b-gguf

## Cloud Setup & Stack

- **App & API:** FastAPI, SQLAlchemy, HTML/JS
- **ML & Inference:** Scikit-learn, `llama-cpp-python`
- **Cloud & CI/CD:** Docker, GitHub Actions (`pytest` + GHCR), Azure Container Apps (4 vCPU / 8 GiB, Scale-to-Zero 0-1), Azure Blob Storage (attachments), Supabase PostgreSQL (`customers`, `orders`, `tickets` with synthetic seed data)

## Run Locally

Without cloud environment variables set, the app falls back to local SQLite and local `./uploads`:

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
pytest -v
```

For cloud deployment, configure the environment variables listed in `.env.example` (`DATABASE_URL`, `AZURE_STORAGE_CONNECTION_STRING`, `HF_GGUF_REPO_ID`, `HF_GGUF_FILENAME`).
