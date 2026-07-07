#!/bin/bash
# =============================================================================
# IndicTrans2 — EC2 Setup Script (t2.medium, Ubuntu, CPU-only)
# Run this on a fresh EC2 instance to get the translation API running.
#
# Usage:
#   chmod +x setup_ec2.sh
#   export HF_TOKEN="your_huggingface_token_here"
#   ./setup_ec2.sh
# =============================================================================

set -euo pipefail

echo "============================================"
echo " IndicTrans2 EC2 Setup (t2.medium / CPU)"
echo "============================================"

# ---- 1. System packages ----
echo "[1/6] Installing system packages..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-pip python3-venv git

# ---- 2. Create project directory ----
echo "[2/6] Setting up project directory..."
cd /home/ubuntu
mkdir -p indictrans2-api
cd indictrans2-api

# ---- 3. Create virtual environment ----
echo "[3/6] Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# ---- 4. Install Python dependencies ----
echo "[4/6] Installing Python dependencies..."
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers sentencepiece sacremoses pandas accelerate
pip install fastapi "uvicorn[standard]"
pip install git+https://github.com/VarunGumma/IndicTransToolkit.git

# ---- 5. HuggingFace login (for gated model) ----
echo "[5/6] Setting up HuggingFace authentication..."
if [ -z "${HF_TOKEN:-}" ]; then
    echo "ERROR: HF_TOKEN environment variable not set!"
    echo "Run: export HF_TOKEN='your_token_here'"
    exit 1
fi
pip install huggingface_hub
python3 -c "from huggingface_hub import login; login(token='${HF_TOKEN}')"
echo "HuggingFace login successful."

# ---- 6. Download model (pre-cache it) ----
echo "[6/6] Pre-downloading IndicTrans2 model..."
python3 -c "
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
model_name = 'ai4bharat/indictrans2-indic-indic-dist-320M'
print('Downloading tokenizer...')
AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
print('Downloading model...')
AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True, low_cpu_mem_usage=True)
print('Model downloaded and cached successfully!')
"

echo ""
echo "============================================"
echo " SETUP COMPLETE!"
echo "============================================"
echo ""
echo "To start the server:"
echo "  cd /home/ubuntu/indictrans2-api"
echo "  source venv/bin/activate"
echo "  export HF_TOKEN='${HF_TOKEN}'"
echo "  uvicorn app:app --host 0.0.0.0 --port 8000"
echo ""
echo "To test (from another terminal):"
echo "  curl http://localhost:8000/health"
echo "  python3 test_threads.py"
echo ""
echo "Make sure your EC2 security group allows inbound TCP on port 8000."
