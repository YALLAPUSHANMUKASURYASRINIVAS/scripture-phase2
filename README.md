# ScriptureRAG (Phase 2)

Citation-grounded AI counselor for the 18 Ashtadasha Mahapuranas, built with ChromaDB (`10,582` indexed chunks), `BAAI/bge-base-en-v1.5` embeddings, `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking, two-layer input guardrails, RAGAS output validation, and a Claude-style multi-model selector with automatic Gemini Flash fallback.

## Supported Models
Only providers whose API keys are configured in Streamlit Secrets (or local `.env`) appear in the model selector:
- **Gemini Flash** (`GEMINI_API_KEY`) — Default & automatic fallback
- **Groq** (`GROQ_API_KEY`)
- **Cohere** (`COHERE_API_KEY`)
- **OpenRouter** (`OPENROUTER_API_KEY`)
- **NVIDIA NIM** (`NVIDIA_API_KEY`)

If any selected provider fails during a query, ScriptureRAG notifies the user and automatically falls back to Gemini Flash.

## Streamlit Community Cloud Deployment
1. Connect this repository on https://share.streamlit.io with main file `app.py`.
2. Add your API keys in **App Settings → Secrets**:
   ```toml
   GEMINI_API_KEY = "your-gemini-key"
   GROQ_API_KEY = "your-groq-key"
   COHERE_API_KEY = "your-cohere-key"
   OPENROUTER_API_KEY = "your-openrouter-key"
   NVIDIA_API_KEY = "your-nvidia-key"
   ```
3. Never commit `.env` or `secrets.toml` to GitHub.
