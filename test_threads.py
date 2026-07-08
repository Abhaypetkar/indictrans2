"""
IndicTrans2 — Multi-Model Translation Test
Tests all three translation directions:
  - English → Indic
  - Indic → English
  - Indic → Indic
Fires translation requests using 10 threads to stress-test the API.

Usage:
    python test_threads.py                          # default: localhost:8000
    python test_threads.py --host 3.14.15.92        # custom EC2 IP
    python test_threads.py --port 9000              # custom port
"""

import argparse
import time
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError


def make_request(url: str, payload: dict) -> dict:
    """Send a POST request and return the JSON response."""
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def test_health(base_url: str):
    """Test the health endpoint."""
    print("=" * 70)
    print("HEALTH CHECK")
    print("=" * 70)
    try:
        with urlopen(f"{base_url}/health", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            print(json.dumps(data, indent=2))
            print("✓ Server is healthy\n")
            return True
    except Exception as e:
        print(f"✗ Health check failed: {e}")
        print(f"  Make sure the server is running at {base_url}")
        return False


def test_single_translate(base_url: str):
    """Test single sentence translation (Hindi → Marathi)."""
    print("=" * 70)
    print("TEST 1: Single Translation (Hindi → Marathi) [indic-indic]")
    print("=" * 70)

    payload = {
        "text": "मैं आज बहुत खुश हूँ क्योंकि मौसम बहुत अच्छा है।",
        "src_lang": "hin_Deva",
        "tgt_lang": "mar_Deva",
    }
    print(f"Input:  {payload['text']}")

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate", payload)
    elapsed = time.perf_counter() - start

    print(f"Output: {result['translation']}")
    print(f"Model:  {result.get('model', 'N/A')}")
    print(f"Time:   {elapsed:.2f}s")
    print()


def test_english_to_hindi(base_url: str):
    """Test English → Hindi translation."""
    print("=" * 70)
    print("TEST 2: Single Translation (English → Hindi) [en-indic]")
    print("=" * 70)

    payload = {
        "text": "India is a great country with diverse cultures and languages.",
        "src_lang": "eng_Latn",
        "tgt_lang": "hin_Deva",
    }
    print(f"Input:  {payload['text']}")

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate", payload)
    elapsed = time.perf_counter() - start

    print(f"Output: {result['translation']}")
    print(f"Model:  {result.get('model', 'N/A')}")
    print(f"Time:   {elapsed:.2f}s")
    print()


def test_hindi_to_english(base_url: str):
    """Test Hindi → English translation."""
    print("=" * 70)
    print("TEST 3: Single Translation (Hindi → English) [indic-en]")
    print("=" * 70)

    payload = {
        "text": "भारत एक महान देश है जिसमें विविध संस्कृतियाँ और भाषाएँ हैं।",
        "src_lang": "hin_Deva",
        "tgt_lang": "eng_Latn",
    }
    print(f"Input:  {payload['text']}")

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate", payload)
    elapsed = time.perf_counter() - start

    print(f"Output: {result['translation']}")
    print(f"Model:  {result.get('model', 'N/A')}")
    print(f"Time:   {elapsed:.2f}s")
    print()


def test_threaded_english_to_indic(base_url: str):
    """Test 10-thread concurrent translation: English → Hindi."""
    print("=" * 70)
    print("TEST 4: 10-Thread Concurrent Translation (English → Hindi)")
    print("=" * 70)

    english_sentences = [
        "The weather is very pleasant today.",
        "I love reading books in my free time.",
        "Delhi is the capital of India.",
        "We must protect the environment.",
        "Education is the most powerful weapon.",
        "My family is very large and loving.",
        "The Ganges is the holiest river in India.",
        "Computers have changed the world.",
        "The sun rises from the east.",
        "Knowledge is the greatest power.",
    ]

    payload = {
        "sentences": english_sentences,
        "src_lang": "eng_Latn",
        "tgt_lang": "hin_Deva",
    }

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate/threaded", payload)
    elapsed = time.perf_counter() - start

    print(f"Total sentences:  {result['total_sentences']}")
    print(f"Model used:       {result.get('model', 'N/A')}")
    print(f"Threads used:     {result['num_threads']}")
    print(f"Total time:       {result['total_time_seconds']}s")
    print(f"Avg per sentence: {result['avg_time_per_sentence']}s")
    print()

    for t in result["translations"]:
        print(f"  [{t['thread']}] ({t['time_seconds']}s)")
        print(f"    English: {t['source']}")
        print(f"    Hindi:   {t['translation']}")
        print()

    if result.get("errors"):
        print(f"  ERRORS: {result['errors']}")
    print()


def test_threaded_hindi_to_marathi(base_url: str):
    """Test 10-thread concurrent translation: Hindi → Marathi."""
    print("=" * 70)
    print("TEST 5: 10-Thread Concurrent Translation (Hindi → Marathi)")
    print("=" * 70)

    hindi_sentences = [
        "भारत एक महान देश है।",
        "आज मौसम बहुत सुहावना है।",
        "मुझे किताबें पढ़ना बहुत पसंद है।",
        "दिल्ली भारत की राजधानी है।",
        "हमें पर्यावरण की रक्षा करनी चाहिए।",
        "शिक्षा सबसे बड़ा हथियार है।",
        "मेरा परिवार बहुत बड़ा है।",
        "गंगा नदी भारत की सबसे पवित्र नदी है।",
        "कंप्यूटर ने दुनिया बदल दी है।",
        "सूरज पूरब से उगता है।",
    ]

    payload = {
        "sentences": hindi_sentences,
        "src_lang": "hin_Deva",
        "tgt_lang": "mar_Deva",
    }

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate/threaded", payload)
    elapsed = time.perf_counter() - start

    print(f"Total sentences:  {result['total_sentences']}")
    print(f"Model used:       {result.get('model', 'N/A')}")
    print(f"Threads used:     {result['num_threads']}")
    print(f"Total time:       {result['total_time_seconds']}s")
    print(f"Avg per sentence: {result['avg_time_per_sentence']}s")
    print()

    for t in result["translations"]:
        print(f"  [{t['thread']}] ({t['time_seconds']}s)")
        print(f"    Hindi:   {t['source']}")
        print(f"    Marathi: {t['translation']}")
        print()

    if result.get("errors"):
        print(f"  ERRORS: {result['errors']}")
    print()


def test_threaded_indic_to_english(base_url: str):
    """Test 10-thread concurrent translation: Hindi → English."""
    print("=" * 70)
    print("TEST 6: 10-Thread Concurrent Translation (Hindi → English)")
    print("=" * 70)

    hindi_sentences = [
        "नमस्ते, आप कैसे हैं?",
        "मुझे हिंदी भाषा बहुत पसंद है।",
        "भारत में अनेक भाषाएँ बोली जाती हैं।",
        "तकनीक ने जीवन को आसान बना दिया है।",
        "पानी बचाओ, जीवन बचाओ।",
        "खेल स्वास्थ्य के लिए बहुत जरूरी है।",
        "संगीत आत्मा का भोजन है।",
        "समय बहुत कीमती है।",
        "ज्ञान सबसे बड़ी शक्ति है।",
        "प्रकृति हमारी माँ है।",
    ]

    payload = {
        "sentences": hindi_sentences,
        "src_lang": "hin_Deva",
        "tgt_lang": "eng_Latn",
    }

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate/threaded", payload)
    elapsed = time.perf_counter() - start

    print(f"Total sentences:  {result['total_sentences']}")
    print(f"Model used:       {result.get('model', 'N/A')}")
    print(f"Threads used:     {result['num_threads']}")
    print(f"Total time:       {result['total_time_seconds']}s")
    print(f"Avg per sentence: {result['avg_time_per_sentence']}s")
    print()

    for t in result["translations"]:
        print(f"  [{t['thread']}] ({t['time_seconds']}s)")
        print(f"    Hindi:   {t['source']}")
        print(f"    English: {t['translation']}")
        print()

    if result.get("errors"):
        print(f"  ERRORS: {result['errors']}")
    print()


def main():
    parser = argparse.ArgumentParser(description="IndicTrans2 Multi-Model Test Script")
    parser.add_argument("--host", default="localhost", help="Server host (default: localhost)")
    parser.add_argument("--port", default=8000, type=int, help="Server port (default: 8000)")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    print(f"\n🔗 Target server: {base_url}\n")

    if not test_health(base_url):
        return

    # Single translation tests (all 3 directions)
    test_single_translate(base_url)
    test_english_to_hindi(base_url)
    test_hindi_to_english(base_url)

    # Threaded tests (all 3 directions)
    test_threaded_english_to_indic(base_url)
    test_threaded_hindi_to_marathi(base_url)
    test_threaded_indic_to_english(base_url)

    print("=" * 70)
    print("ALL TESTS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
