# YourDOST Feedback Intelligence Pipeline

AI analytics pipeline for the YourDOST (third-party mental health & counselling service) student feedback survey at IILM Greater Noida. Reads Tally-written Google Sheet responses, runs deterministic math, labels open text with Groq, synthesizes a master intelligence summary, and serves results over FastAPI.

## Architecture

```
Tally form → Google Sheet (Form Responses 1)
                ↓
  labelling.py (hourly via n8n) → Enriched tab (per-row AI columns)
                ↓
  synthesis.py (4x/day via n8n) → Intelligence + Flags + Archive tabs
                ↓
  api.py (FastAPI on port 8005) → /dashboard JSON → Next.js
```

## Files

| File | Purpose |
|---|---|
| `sheets_client.py` | All Google Sheets read/write |
| `math_engine.py` | All math (no API calls) |
| `prompts.py` | Groq prompt templates |
| `groq_client.py` | Groq HTTP client + safe JSON parsing |
| `labelling.py` | Per-row labelling job (n8n hourly) |
| `synthesis.py` | Math narrative + master summary (n8n every 4h) |
| `api.py` | FastAPI dashboard endpoint |
| `test_with_real_data.py` | Validates math engine offline |

## Google Service Account Setup

1. Go to https://console.cloud.google.com → create a project.
2. APIs & Services → Enable: **Google Sheets API** and **Google Drive API**.
3. IAM & Admin → Service Accounts → Create service account.
4. Once created, open it → Keys → Add Key → JSON. Download the JSON file.
5. Copy the file's `client_email` value (e.g. `xyz@project.iam.gserviceaccount.com`).
6. Open your Google Sheet → Share → paste that email → grant **Editor** role.

## Sheet Setup

Open the sheet titled **"YourDOST Feedback - IILM Greater Noida"** and create these tabs (exact names):

- `Form Responses 1` — Tally writes here. **Never modify.**
- `Enriched` — header row auto-created on first run.
- `Intelligence` — leave empty, synthesis populates A1-A3.
- `Flags` — leave empty.
- `Archive` — leave empty.
- `Lock` — leave empty.

## Install

```bash
cd yourdost_pipeline
python -m pip install -r requirements.txt
cp .env.example .env
# edit .env with your real values
```

## Environment Variables (`.env`)

```
GOOGLE_SERVICE_ACCOUNT_JSON=/absolute/path/to/sa.json
GOOGLE_SHEET_ID=1aBcDeFgH...      # the long ID from the sheet URL
GROQ_KEY_1=gsk_...                # used for per-row labelling
GROQ_KEY_2=gsk_...                # used for synthesis
API_PORT=8005
```

## Manual Testing

**Math engine — no API keys needed:**
```bash
python test_with_real_data.py
# expect: ALL ASSERTIONS PASSED
```

**Labelling job:**
```bash
python labelling.py
# expect: stepwise [STEP N] logs, then exit 0
```

**Synthesis job:**
```bash
python synthesis.py
# expect: stepwise [STEP N] logs, writes Intelligence + Flags + Archive
```

**Start API server:**
```bash
python api.py
# OR: uvicorn api:app --host 0.0.0.0 --port 8005
curl http://localhost:8005/health
curl http://localhost:8005/dashboard
```

## n8n Execute Command Nodes

**Labelling (cron: every hour):**
```
cd /opt/yourdost_pipeline && /usr/bin/python3 labelling.py
```

**Synthesis (cron: every 4 hours):**
```
cd /opt/yourdost_pipeline && /usr/bin/python3 synthesis.py
```

Both scripts exit with code `0` on success, `1` on failure — n8n will surface failures.

## Expected Output

`labelling.py` prints:
```
[STEP 1] Initialising SheetsClient
[STEP 2] Syncing new responses to Enriched
[SYNC] N new row(s) appended to Enriched.
[STEP 3] Fetching unprocessed rows
[STEP 4] Processing M of N unprocessed row(s)
...
[STEP 11] Done. Processed M of N row(s).
```

`synthesis.py` prints `[STEP 1]` through `[STEP 10] Synthesis complete.`

`api.py` `/dashboard` returns JSON with keys: `last_updated`, `kpis`, `distributions`, `flag_cards`, `master_insight`, `enriched_feed`, `bifurcated`.

## Production Notes (2GB DigitalOcean Ubuntu)

- Run FastAPI under systemd or pm2 on port 8005.
- n8n triggers labelling.py + synthesis.py — no need to keep them resident.
- Synthesis uses a `Lock` tab to prevent concurrent runs.
- Groq calls retry 3x with 5s backoff before failing the script.
- Labelling caps at 10 rows per run — n8n's hourly cadence keeps queue flat.
- All Sheets writes are batched.
