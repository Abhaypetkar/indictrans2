"""
IndicTrans2 Translation API — FastAPI Service
Deploys three ai4bharat/indictrans2 models for full translation coverage:
  - indictrans2-en-indic-dist-200M    (English → Indic)
  - indictrans2-indic-en-dist-200M    (Indic → English)
  - indictrans2-indic-indic-dist-320M (Indic ↔ Indic)
Supports 10-thread concurrent translation via ThreadPoolExecutor.
Designed for EC2 t2.large (CPU-only, 8GB RAM).
"""

import time
import inspect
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
# Supported language codes (FLORES-200 format)
# ---------------------------------------------------------------------------
INDIC_LANGUAGES = {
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

SUPPORTED_LANGUAGES = {
    "eng_Latn": "English",
    **INDIC_LANGUAGES,
}

# ---------------------------------------------------------------------------
# Model registry — three models for full coverage
# ---------------------------------------------------------------------------
DEVICE = "cpu"  # t2.large — CPU only
NUM_THREADS = 10

MODEL_CONFIGS = {
    "en-indic": {
        "name": "ai4bharat/indictrans2-en-indic-dist-200M",
        "description": "English → Indic",
    },
    "indic-en": {
        "name": "ai4bharat/indictrans2-indic-en-dist-200M",
        "description": "Indic → English",
    },
    "indic-indic": {
        "name": "ai4bharat/indictrans2-indic-indic-dist-320M",
        "description": "Indic ↔ Indic",
    },
}

# ---------------------------------------------------------------------------
# Monkey-patch helper for IndicTrans2 decoder past_key_values bug
# ---------------------------------------------------------------------------

def _has_invalid_cache(pkv):
    """Check if past_key_values contains None at any nesting level."""
    if pkv is None:
        return False
    try:
        first_layer = pkv[0]
        if first_layer is None:
            return True
        if hasattr(first_layer, "__getitem__") and first_layer[0] is None:
            return True
    except (IndexError, TypeError):
        return True
    return False


def _apply_decoder_patch(model, model_key):
    """
    Monkey-patch a model's decoder to fix the past_key_values bug.
    The cached modeling_indictrans.py (line 1361) does:
        past_key_values[0][0].shape[2] if past_key_values is not None else 0
    but during beam search, past_key_values can be a nested tuple like
    ((None, None), ...) which passes 'is not None' but crashes on .shape.
    """
    original_forward = model.model.decoder.forward

    # Find positional index of past_key_values
    params = list(inspect.signature(original_forward).parameters.keys())
    pkv_idx = params.index("past_key_values") if "past_key_values" in params else None

    def patched_forward(*args, **kwargs):
        if "past_key_values" in kwargs and _has_invalid_cache(kwargs["past_key_values"]):
            kwargs["past_key_values"] = None
        elif pkv_idx is not None and pkv_idx < len(args) and _has_invalid_cache(args[pkv_idx]):
            args = list(args)
            args[pkv_idx] = None
            args = tuple(args)
        return original_forward(*args, **kwargs)

    model.model.decoder.forward = patched_forward
    logger.info(f"  Applied decoder monkey-patch for {model_key}")


# ---------------------------------------------------------------------------
# Load all three models at startup
# ---------------------------------------------------------------------------
logger.info(f"Device: {DEVICE} | Translation threads: {NUM_THREADS}")
logger.info("Loading 3 IndicTrans2 models...")

MODELS = {}

for key, config in MODEL_CONFIGS.items():
    logger.info(f"  Loading {key}: {config['name']}")

    tok = AutoTokenizer.from_pretrained(config["name"], trust_remote_code=True)
    mdl = AutoModelForSeq2SeqLM.from_pretrained(
        config["name"],
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    ).to(DEVICE)
    mdl.eval()

    _apply_decoder_patch(mdl, key)

    MODELS[key] = {
        "model": mdl,
        "tokenizer": tok,
        "name": config["name"],
        "description": config["description"],
    }

logger.info("All 3 models loaded successfully. Ready to serve requests.")


# ---------------------------------------------------------------------------
# Model routing — pick the right model for a language pair
# ---------------------------------------------------------------------------

def _get_model_key(src_lang: str, tgt_lang: str) -> str:
    """Return the model registry key for a given src->tgt language pair."""
    if src_lang == "eng_Latn":
        return "en-indic"
    elif tgt_lang == "eng_Latn":
        return "indic-en"
    else:
        return "indic-indic"


def _get_model_and_tokenizer(src_lang: str, tgt_lang: str):
    """Return (model, tokenizer, model_key) for a language pair."""
    key = _get_model_key(src_lang, tgt_lang)
    entry = MODELS[key]
    return entry["model"], entry["tokenizer"], key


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

    # Select the right model for this language pair
    mdl, tok, model_key = _get_model_and_tokenizer(src_lang, tgt_lang)

    # Preprocess — prepend language tags (thread-safe, no shared state)
    cleaned = preprocess_text(text, src_lang, tgt_lang)

    # Tokenizer + model inference (locked — PyTorch generate is not thread-safe)
    with model_lock:
        inputs = tok(
            cleaned,
            padding="longest",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.inference_mode():
            outputs = mdl.generate(
                **inputs,
                num_beams=num_beams,
                num_return_sequences=1,
                max_length=max_length,
            )

    # Decode
    translations = tok.batch_decode(
        outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True
    )

    # Postprocess
    translations = [postprocess_text(t) for t in translations]

    elapsed = time.perf_counter() - start
    logger.info(f"[{thread_name}] [{model_key}] Translated in {elapsed:.2f}s: {text[:50]}...")

    return {
        "source": text,
        "translation": translations[0],
        "model": model_key,
        "thread": thread_name,
        "time_seconds": round(elapsed, 3),
    }


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="IndicTrans2 Translation API",
    description="Full translation coverage: English↔Indic + Indic↔Indic using three "
                "ai4bharat/indictrans2 models. Supports 10-thread concurrent translation.",
    version="2.0.0",
)


@app.get("/health")
def health():
    """Health check — returns loaded models and device status."""
    return {
        "status": "healthy",
        "device": DEVICE,
        "num_threads": NUM_THREADS,
        "active_threads": threading.active_count(),
        "models": {
            key: {"name": entry["name"], "description": entry["description"]}
            for key, entry in MODELS.items()
        },
    }


@app.get("/languages")
def languages():
    """List all supported language codes."""
    return {
        "supported_languages": SUPPORTED_LANGUAGES,
        "total": len(SUPPORTED_LANGUAGES),
        "directions": {
            "en-indic": "English -> any Indic language",
            "indic-en": "Any Indic language -> English",
            "indic-indic": "Any Indic language -> any other Indic language",
        },
        "note": "Use these codes as src_lang and tgt_lang values.",
    }


@app.post("/translate")
def translate(req: TranslateRequest):
    """Translate a single sentence. Auto-selects the correct model."""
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

    # Select the right model
    mdl, tok, model_key = _get_model_and_tokenizer(req.src_lang, req.tgt_lang)

    start = time.perf_counter()

    # Preprocess all at once — prepend language tags
    cleaned = [preprocess_text(s, req.src_lang, req.tgt_lang) for s in req.sentences]

    inputs = tok(
        cleaned,
        padding="longest",
        truncation=True,
        max_length=256,
        return_tensors="pt",
    ).to(DEVICE)

    with torch.inference_mode():
        outputs = mdl.generate(**inputs, num_beams=5, num_return_sequences=1, max_length=256)

    translations = tok.batch_decode(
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
        "model": model_key,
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
        "model": _get_model_key(req.src_lang, req.tgt_lang),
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
