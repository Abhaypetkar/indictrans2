# IndicTrans2 FastAPI — EC2 Deployment

Deploys **three ai4bharat/indictrans2 models** as a FastAPI translation service on EC2 (t2.large, CPU-only).  
Supports **English↔Indic + Indic↔Indic** translation with **10-thread concurrency**.

## Models

| Direction | Model | Params |
|-----------|-------|--------|
| English → Indic | `ai4bharat/indictrans2-en-indic-dist-200M` | 200M |
| Indic → English | `ai4bharat/indictrans2-indic-en-dist-200M` | 200M |
| Indic ↔ Indic | `ai4bharat/indictrans2-indic-indic-dist-320M` | 320M |

The API **auto-selects** the correct model based on your `src_lang` and `tgt_lang`.

## Quick Start (EC2)

### 1. Launch EC2 Instance
- **Instance**: `t2.large` (2 vCPU, 8GB RAM)
- **AMI**: Amazon Linux 2 or Ubuntu 22.04 LTS
- **Storage**: 30GB+ (3 models total ~3GB)
- **Security Group**: Allow inbound TCP on port **8000**

### 2. SSH into Instance & Run Setup

```bash
ssh -i your-key.pem ec2-user@<EC2_PUBLIC_IP>

# Set your HuggingFace token (required — model is gated)
export HF_TOKEN="hf_yourTokenHere"

# Clone the repo
git clone https://github.com/Abhaypetkar/indictrans2.git
cd indictrans2

# Run the setup script
chmod +x setup_ec2.sh
./setup_ec2.sh
```

### 3. Start the Server

```bash
cd /home/ec2-user/indictrans2
source venv/bin/activate
export HF_TOKEN="hf_yourTokenHere"

# Start FastAPI server
uvicorn app:app --host 0.0.0.0 --port 8000

# Or run in background:
nohup uvicorn app:app --host 0.0.0.0 --port 8000 > server.log 2>&1 &
```

## API Endpoints

### `GET /health` — Health Check
```bash
curl http://<EC2_IP>:8000/health
```
Returns status of all 3 loaded models.

### `GET /languages` — List Supported Languages
```bash
curl http://<EC2_IP>:8000/languages
```

### `POST /translate` — Single Translation (auto-routes model)

**English → Hindi:**
```bash
curl -X POST http://<EC2_IP>:8000/translate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "India is a great country.",
    "src_lang": "eng_Latn",
    "tgt_lang": "hin_Deva"
  }'
```

**Hindi → English:**
```bash
curl -X POST http://<EC2_IP>:8000/translate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "भारत एक महान देश है।",
    "src_lang": "hin_Deva",
    "tgt_lang": "eng_Latn"
  }'
```

**Hindi → Marathi (Indic↔Indic):**
```bash
curl -X POST http://<EC2_IP>:8000/translate \
  -H "Content-Type: application/json" \
  -d '{
    "text": "मैं आज बहुत खुश हूँ।",
    "src_lang": "hin_Deva",
    "tgt_lang": "mar_Deva"
  }'
```

### `POST /translate/batch` — Batch Translation (Sequential)
```bash
curl -X POST http://<EC2_IP>:8000/translate/batch \
  -H "Content-Type: application/json" \
  -d '{
    "sentences": [
      "Hello, how are you?",
      "Education is the most powerful weapon."
    ],
    "src_lang": "eng_Latn",
    "tgt_lang": "hin_Deva"
  }'
```

### `POST /translate/threaded` — 10-Thread Concurrent Translation 🔥
```bash
curl -X POST http://<EC2_IP>:8000/translate/threaded \
  -H "Content-Type: application/json" \
  -d '{
    "sentences": [
      "The weather is very pleasant today.",
      "I love reading books.",
      "Delhi is the capital of India.",
      "We must protect the environment.",
      "Education is the most powerful weapon."
    ],
    "src_lang": "eng_Latn",
    "tgt_lang": "hin_Deva"
  }'
```

## Run the Test Script

```bash
# Test against localhost
python3 test_threads.py

# Test against EC2
python3 test_threads.py --host <EC2_PUBLIC_IP> --port 8000
```

The test script runs 6 tests covering all 3 directions:
1. **Single translation** — Hindi → Marathi (indic-indic)
2. **Single translation** — English → Hindi (en-indic)
3. **Single translation** — Hindi → English (indic-en)
4. **10-thread concurrent** — English → Hindi (10 sentences)
5. **10-thread concurrent** — Hindi → Marathi (10 sentences)
6. **10-thread concurrent** — Hindi → English (10 sentences)

## Supported Language Codes

| Language    | Code        |
|-------------|-------------|
| **English** | `eng_Latn`  |
| Hindi       | `hin_Deva`  |
| Marathi     | `mar_Deva`  |
| Sanskrit    | `san_Deva`  |
| Bengali     | `ben_Beng`  |
| Tamil       | `tam_Taml`  |
| Telugu      | `tel_Telu`  |
| Gujarati    | `guj_Gujr`  |
| Kannada     | `kan_Knda`  |
| Malayalam   | `mal_Mlym`  |
| Punjabi     | `pan_Guru`  |
| Odia        | `ory_Orya`  |
| Urdu        | `urd_Arab`  |
| Assamese    | `asm_Beng`  |
| Nepali      | `npi_Deva`  |
| Konkani     | `gom_Deva`  |
| Bodo        | `brx_Deva`  |
| Dogri       | `doi_Deva`  |
| Maithili    | `mai_Deva`  |
| Santali     | `sat_Olck`  |
| Kashmiri    | `kas_Arab`  |
| Sindhi      | `snd_Arab`  |
| Manipuri    | `mni_Mtei`  |

## Performance Notes (t2.large, CPU)

- **Single sentence**: ~5–15 seconds
- **10 sentences (threaded)**: ~50–150 seconds total (model inference is serialized via lock; pre/post-processing runs in parallel)
- **Startup time**: ~60–120 seconds (loading 3 models into memory)
- **RAM usage**: ~3–4 GB (3 models in float32)
- **Throughput**: Model inference on CPU is the bottleneck. GPU would be 10-50x faster.

## FastAPI Docs

Once the server is running, visit:
- **Swagger UI**: `http://<EC2_IP>:8000/docs`
- **ReDoc**: `http://<EC2_IP>:8000/redoc`
