"""
IndicTrans2 Translation API — FastAPI Service
Deploys ai4bharat/indictrans2-indic-indic-dist-320M for Indic↔Indic translation.
Supports 10-thread concurrent translation via ThreadPoolExecutor.
Designed for EC2 t2.medium (CPU-only).
"""

import time
import threading
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import re
import unicodedata

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported language codes (Indic-Indic, FLORES-200 format)
# ---------------------------------------------------------------------------
SUPPORTED_LANGUAGES = {
    "asm_Beng": "Assamese",
    "ben_Beng": "Bengali",
    "brx_Deva": "Bodo",
    "doi_Deva": "Dogri",
    "gom_Deva": "Konkani",
    "guj_Gujr": "Gujarati",
    "hin_Deva": "Hindi",
    "kan_Knda": "Kannada",
    "kas_Arab": "Kashmiri (Arabic)",
    "kas_Deva": "Kashmiri (Devanagari)",
    "mai_Deva": "Maithili",
    "mal_Mlym": "Malayalam",
    "mar_Deva": "Marathi",
    "mni_Beng": "Manipuri (Bengali)",
    "mni_Mtei": "Manipuri (Meitei)",
    "npi_Deva": "Nepali",
    "ory_Orya": "Odia",
    "pan_Guru": "Punjabi",
    "san_Deva": "Sanskrit",
    "sat_Olck": "Santali",
    "snd_Arab": "Sindhi (Arabic)",
    "snd_Deva": "Sindhi (Devanagari)",
    "tam_Taml": "Tamil",
    "tel_Telu": "Telugu",
    "urd_Arab": "Urdu",
}

# ---------------------------------------------------------------------------
# Model setup (loaded once at startup)
# ---------------------------------------------------------------------------
MODEL_NAME = "ai4bharat/indictrans2-indic-indic-dist-320M"
DEVICE = "cpu"  # t2.medium — CPU only
NUM_THREADS = 10

logger.info(f"Loading model: {MODEL_NAME}")
logger.info(f"Device: {DEVICE} | Translation threads: {NUM_THREADS}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_NAME,
    trust_remote_code=True,
    low_cpu_mem_usage=True,  # important for t2.medium (4GB RAM)
).to(DEVICE)
model.eval()

# ---------------------------------------------------------------------------
# Monkey-patch: fix IndicTrans2 decoder past_key_values bug
# The cached modeling_indictrans.py (line 1361) does:
#     past_key_values[0][0].shape[2] if past_key_values is not None else 0
# but during beam search, past_key_values can be a nested tuple like
# ((None, None), (None, None), ...) which passes "is not None" but crashes
# on past_key_values[0][0].shape. This patch sanitizes the input.
# ---------------------------------------------------------------------------
import inspect

_original_decoder_forward = model.model.decoder.forward

# Find the positional index of past_key_values in the decoder's signature
# so we can intercept it whether passed as arg or kwarg
_decoder_params = list(inspect.signature(_original_decoder_forward).parameters.keys())
_pkv_idx = _decoder_params.index("past_key_values") if "past_key_values" in _decoder_params else None


def _has_invalid_cache(pkv):
    """Check if past_key_values contains None at any nesting level."""
    if pkv is None:
        return False
    try:
        first_layer = pkv[0]
        if first_layer is None:
            return True
        # Nested structure: ((key_tensor, value_tensor), ...)
        if hasattr(first_layer, "__getitem__") and first_layer[0] is None:
            return True
    except (IndexError, TypeError):
        return True
    return False


def _patched_decoder_forward(*args, **kwargs):
    # Check kwargs first
    if "past_key_values" in kwargs and _has_invalid_cache(kwargs["past_key_values"]):
        kwargs["past_key_values"] = None
    # Check positional args
    elif _pkv_idx is not None and _pkv_idx < len(args) and _has_invalid_cache(args[_pkv_idx]):
        args = list(args)
        args[_pkv_idx] = None
        args = tuple(args)
    return _original_decoder_forward(*args, **kwargs)


model.model.decoder.forward = _patched_decoder_forward
logger.info("Applied decoder monkey-patch for past_key_values bug.")

# ---------------------------------------------------------------------------
# Lightweight preprocessing (replaces IndicTransToolkit)
# ---------------------------------------------------------------------------

# Zero-width and invisible Unicode characters to strip
_ZERO_WIDTH_CHARS = re.compile(
    "[\u200b\u200c\u200d\u200e\u200f\u202a\u202b\u202c\u202d\u202e"
    "\u2060\u2061\u2062\u2063\u2064\u2066\u2067\u2068\u2069\ufeff]"
)


def preprocess_text(text: str, src_lang: str, tgt_lang: str) -> str:
    """
    Minimal preprocessing for IndicTrans2 input.
    - Unicode NFC normalization (canonical decomposition + composition)
    - Strip zero-width / invisible characters
    - Collapse multiple spaces, strip leading/trailing whitespace
    - Prepend language tags: the IndicTrans2 tokenizer expects input
      in the format "<src_lang> <tgt_lang> text"
    """
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH_CHARS.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()
    return f"{src_lang} {tgt_lang} {text}"


def postprocess_text(text: str) -> str:
    """
    Minimal postprocessing for IndicTrans2 output.
    - Strip extra whitespace
    - Remove spaces before punctuation (Devanagari danda, purna viram, etc.)
    """
    text = text.strip()
    # Remove space before common Indic punctuation
    text = re.sub(r"\s+([।॥,;:!?\.\)\]\}])", r"\1", text)
    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text)
    return text


# Lock for thread-safe model inference (PyTorch generate() is not thread-safe)
model_lock = threading.Lock()

# Thread pool with 10 workers
thread_pool = ThreadPoolExecutor(max_workers=NUM_THREADS, thread_name_prefix="translator")

logger.info("Model loaded successfully. Ready to serve requests.")

# ---------------------------------------------------------------------------
# Request/Response schemas
# ---------------------------------------------------------------------------

class TranslateRequest(BaseModel):
    text: str = Field(..., description="Text to translate")
    src_lang: str = Field("hin_Deva", description="Source language code (FLORES-200)")
    tgt_lang: str = Field("mar_Deva", description="Target language code (FLORES-200)")


class BatchTranslateRequest(BaseModel):
    sentences: List[str] = Field(..., description="List of sentences to translate")
    src_lang: str = Field("hin_Deva", description="Source language code")
    tgt_lang: str = Field("mar_Deva", description="Target language code")


class ThreadedTranslateRequest(BaseModel):
    sentences: List[str] = Field(..., description="List of sentences (sent to 10 threads)")
    src_lang: str = Field("hin_Deva", description="Source language code")
    tgt_lang: str = Field("mar_Deva", description="Target language code")
    num_beams: Optional[int] = Field(5, description="Beam search width")
    max_length: Optional[int] = Field(256, description="Max output token length")


# ---------------------------------------------------------------------------
# Core translation function
# ---------------------------------------------------------------------------

def translate_single(
    text: str,
    src_lang: str,
    tgt_lang: str,
    num_beams: int = 5,
    max_length: int = 256,
) -> dict:
    """Translate a single sentence. Thread-safe via model_lock."""
    start = time.perf_counter()
    thread_name = threading.current_thread().name

    # Preprocess — prepend language tags (thread-safe, no shared state)
    cleaned = preprocess_text(text, src_lang, tgt_lang)

    # Tokenizer + model inference (locked — PyTorch generate is not thread-safe)
    with model_lock:
        inputs = tokenizer(
            cleaned,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=1,
                max_length=max_length,
            )

    # Decode
    translations = tokenizer.batch_decode(
        outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )

    # Postprocess
    translations = [postprocess_text(t) for t in translations]

    elapsed = time.perf_counter() - start
    logger.info(f"[{thread_name}] Translated in {elapsed:.2f}s: {text[:50]}...")

    return {
        "source": text,
        "translation": translations[0],
        "thread": thread_name,
        "time_seconds": round(elapsed, 3),
    }


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="IndicTrans2 Translation API",
    description="Indic↔Indic translation using ai4bharat/indictrans2-indic-indic-dist-320M. "
                "Supports 10-thread concurrent translation.",
    version="1.0.0",
)


@app.get("/health")
def health():
    """Health check — returns model info and device status."""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "device": DEVICE,
        "num_threads": NUM_THREADS,
        "active_threads": threading.active_count(),
    }


@app.get("/languages")
def languages():
    """List all supported Indic language codes."""
    return {
        "supported_languages": SUPPORTED_LANGUAGES,
        "total": len(SUPPORTED_LANGUAGES),
        "note": "Use these codes as src_lang and tgt_lang values.",
    }


@app.post("/translate")
def translate(req: TranslateRequest):
    """Translate a single sentence."""
    _validate_langs(req.src_lang, req.tgt_lang)
    result = translate_single(req.text, req.src_lang, req.tgt_lang)
    return {
        "src_lang": req.src_lang,
        "tgt_lang": req.tgt_lang,
        **result,
    }


@app.post("/translate/batch")
def translate_batch(req: BatchTranslateRequest):
    """Translate a batch of sentences sequentially (single-threaded)."""
    _validate_langs(req.src_lang, req.tgt_lang)

    start = time.perf_counter()

    # Preprocess all at once — prepend language tags
    cleaned = [preprocess_text(s, req.src_lang, req.tgt_lang) for s in req.sentences]

    inputs = tokenizer(
        cleaned,
        padding="longest",
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = model.generate(**inputs, num_beams=5, num_return_sequences=1, max_length=256)

    translations = tokenizer.batch_decode(
        outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )

    translations = [postprocess_text(t) for t in translations]
    elapsed = time.perf_counter() - start

    results = []
    for src, tgt in zip(req.sentences, translations):
        results.append({"source": src, "translation": tgt})

    return {
        "src_lang": req.src_lang,
        "tgt_lang": req.tgt_lang,
        "total_sentences": len(req.sentences),
        "total_time_seconds": round(elapsed, 3),
        "translations": results,
    }


@app.post("/translate/threaded")
def translate_threaded(req: ThreadedTranslateRequest):
    """
    Translate sentences using 10 concurrent threads.
    Each sentence is submitted to the ThreadPoolExecutor.
    Model inference is serialized via a lock, but pre/post-processing
    runs in parallel across threads.
    """
    _validate_langs(req.src_lang, req.tgt_lang)

    if not req.sentences:
        raise HTTPException(status_code=400, detail="No sentences provided")

    start = time.perf_counter()
    futures = {}

    # Submit each sentence to the thread pool
    for idx, sentence in enumerate(req.sentences):
        future = thread_pool.submit(
            translate_single,
            sentence,
            req.src_lang,
            req.tgt_lang,
            req.num_beams,
            req.max_length,
        )
        futures[future] = idx

    # Collect results in order
    results = [None] * len(req.sentences)
    errors = []

    for future in as_completed(futures):
        idx = futures[future]
        try:
            result = future.result()
            result["index"] = idx
            results[idx] = result
        except Exception as e:
            logger.error(f"Thread error for sentence {idx}: {e}")
            errors.append({"index": idx, "error": str(e)})

    total_time = time.perf_counter() - start

    return {
        "src_lang": req.src_lang,
        "tgt_lang": req.tgt_lang,
        "num_threads": NUM_THREADS,
        "total_sentences": len(req.sentences),
        "total_time_seconds": round(total_time, 3),
        "avg_time_per_sentence": round(total_time / max(len(req.sentences), 1), 3),
        "translations": [r for r in results if r is not None],
        "errors": errors if errors else None,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _validate_langs(src_lang: str, tgt_lang: str):
    if src_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported src_lang: '{src_lang}'. Use GET /languages for supported codes.",
        )
    if tgt_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported tgt_lang: '{tgt_lang}'. Use GET /languages for supported codes.",
        )
    if src_lang == tgt_lang:
        raise HTTPException(
            status_code=400,
            detail="src_lang and tgt_lang must be different.",
        )
