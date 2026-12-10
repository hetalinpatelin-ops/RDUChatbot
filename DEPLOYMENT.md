# RDU Chatbot - Compute Engine Deployment

This replaces Streamlit Cloud with a self-hosted FastAPI + Nginx stack on Google Compute Engine.

## Architecture

```
VM (Compute Engine)
├── Docker container: FastAPI backend (port 8000)
├── Docker container: Nginx reverse proxy (port 80/443)
├── Persistent volume: ./chroma_db  (ChromaDB vector store)
├── Persistent volume: ./data       (SQLite feedback + logs)
└── Mounted: ./documents            (knowledge base files)
```

## Prerequisites

- Google Cloud Compute Engine VM (e2-micro free tier works)
- Docker installed on the VM
- Gemini API key from [Google AI Studio](https://aistudio.google.com/app/apikey)

## Deployment Steps

### 1. SSH into your VM

```bash
gcloud compute ssh <VM_NAME>
```

### 2. Run the deploy script

```bash
git clone https://github.com/hetalinpatelin-ops/RDUChatbot.git
cd RDUChatbot
chmod +x deploy.sh
./deploy.sh
```

### 3. Configure your API key

Edit `.env` and add your Gemini API key:

```bash
nano .env
```

Set `GOOGLE_API_KEY=your_actual_key_here`

Then restart:

```bash
docker compose restart kb-api
```

### 4. Access the app

- **Chat UI**: `http://<VM_IP>`
- **API docs**: `http://<VM_IP>/docs`
- **Health**: `http://<VM_IP>/health`

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web chat UI |
| GET | `/health` | Health check |
| POST | `/chat` | Send a chat message |
| POST | `/ingest` | Ingest documents from folder |
| GET | `/stats` | Collection statistics |
| GET | `/feedback` | List feedback entries |
| POST | `/feedback` | Add feedback |
| DELETE | `/feedback/{id}` | Delete feedback |
| PUT | `/feedback/{id}` | Update feedback |
| GET | `/inspect` | Inspect indexed chunks |
| POST | `/setup-llm` | Configure LLM (gemini/local) |
| GET | `/logs` | View application logs |

## Persistent Data

- **ChromaDB** (`./chroma_db/`): Vector embeddings survive container restarts
- **SQLite** (`./data/local.db`): Feedback and logs survive container restarts
- **Documents** (`./documents/`): Knowledge base source files

## Local LLM (Optional)

Instead of Gemini, you can use a local LLM (e.g., Ollama):

1. Set `LOCAL_LLM_BASE_URL=http://<ollama-host>:11434/v1`
2. Call `POST /setup-llm` with `{"provider": "local", "api_key": "dummy", "model": "llama3.2", "base_url": "http://localhost:11434/v1"}`

## Management

```bash
# View logs
docker compose logs -f kb-api

# Restart
docker compose restart

# Stop
docker compose down

# Rebuild after code changes
docker compose up -d --build

# Backup ChromaDB
tar czf chroma_backup.tar.gz chroma_db/

# Backup SQLite
cp data/local.db local.db.backup
```

## Differences from Streamlit Version

| Feature | Streamlit | Compute Engine |
|---------|-----------|----------------|
| Frontend | Streamlit UI | FastAPI + HTML/JS |
| Feedback storage | Supabase (cloud) or JSONL (local) | SQLite (local) |
| ChromaDB persistence | Ephemeral (lost on redeploy) | Persistent volume |
| Admin UI | Sidebar in Streamlit | HTML panel in web UI |
| Document ingestion | Button in UI | API endpoint `/ingest` |
| Scaling | Shared CPU, cold starts | Dedicated VM, always running |
| Cost | Free (shared) | Free tier (e2-micro) or paid |
