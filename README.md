# IndicTrans2 FastAPI — EC2 Deployment

Deploys `ai4bharat/indictrans2-indic-indic-dist-320M` as a FastAPI translation service on EC2 (t2.medium, CPU-only).  
Supports **10-thread concurrent translation** for any Indic↔Indic language pair.

## Quick Start (EC2)

### 1. Launch EC2 Instance
- **Instance**: `t2.medium` (2 vCPU, 4GB RAM)
- **AMI**: Ubuntu 22.04 LTS
- **Storage**: 20GB+ (model is ~1.3GB)
- **Security Group**: Allow inbound TCP on port **8000**

### 2. SSH into Instance & Run Setup

```bash
ssh -i your-key.pem ubuntu@<EC2_PUBLIC_IP>

# Set your HuggingFace token (required — model is gated)
export HF_TOKEN="hf_yourTokenHere"

# Upload project files (from your local machine)
# scp -i your-key.pem -r ./indic/* ubuntu@<EC2_PUBLIC_IP>:/home/ubuntu/indictrans2-api/

# Run the setup script
chmod +x setup_ec2.sh
./setup_ec2.sh
```

### 3. Copy App Files to EC2

```bash
# From your local machine:
scp -i your-key.pem app.py test_threads.py ubuntu@<EC2_PUBLIC_IP>:/home/ubuntu/indictrans2-api/
```

### 4. Start the Server

```bash
cd /home/ubuntu/indictrans2-api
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

### `GET /languages` — List Supported Languages
```bash
curl http://<EC2_IP>:8000/languages
```

### `POST /translate` — Single Translation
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
      "भारत एक महान देश है।",
      "शिक्षा सबसे बड़ा हथियार है।"
    ],
    "src_lang": "hin_Deva",
    "tgt_lang": "mar_Deva"
  }'
```

### `POST /translate/threaded` — 10-Thread Concurrent Translation 🔥
```bash
curl -X POST http://<EC2_IP>:8000/translate/threaded \
  -H "Content-Type: application/json" \
  -d '{
    "sentences": [
      "भारत एक महान देश है।",
      "आज मौसम बहुत सुहावना है।",
      "मुझे किताबें पढ़ना बहुत पसंद है।",
      "दिल्ली भारत की राजधानी है।",
      "हमें पर्यावरण की रक्षा करनी चाहिए।",
      "शिक्षा सबसे बड़ा हथियार है।",
      "मेरा परिवार बहुत बड़ा है।",
      "गंगा नदी भारत की सबसे पवित्र नदी है।",
      "कंप्यूटर ने दुनिया बदल दी है।",
      "सूरज पूरब से उगता है।"
    ],
    "src_lang": "hin_Deva",
    "tgt_lang": "mar_Deva"
  }'
```

## Run the Test Script

```bash
# Test against localhost
python3 test_threads.py

# Test against EC2
python3 test_threads.py --host <EC2_PUBLIC_IP> --port 8000
```

The test script runs 4 tests:
1. **Single translation** — Hindi → Marathi
2. **10-thread concurrent** — Hindi → Marathi (10 sentences)
3. **10-thread concurrent** — Sanskrit → Hindi (10 sentences)
4. **10 parallel HTTP requests** — Stress test with 10 simultaneous clients

## Supported Language Codes

| Language    | Code        |
|-------------|-------------|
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

## Performance Notes (t2.medium, CPU)

- **Single sentence**: ~5–15 seconds
- **10 sentences (threaded)**: ~50–150 seconds total (model inference is serialized via lock; pre/post-processing runs in parallel)
- **Throughput**: Model inference on CPU is the bottleneck. Threads help overlap I/O and preprocessing but GPU would be 10-50x faster.

## FastAPI Docs

Once the server is running, visit:
- **Swagger UI**: `http://<EC2_IP>:8000/docs`
- **ReDoc**: `http://<EC2_IP>:8000/redoc`
