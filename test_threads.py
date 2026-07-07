"""
IndicTrans2 — 10-Thread Concurrent Translation Test
Fires translation requests using 10 threads to stress-test the API.
Tests Hindi→Marathi and Sanskrit→Hindi language pairs.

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
    """Test single sentence translation."""
    print("=" * 70)
    print("TEST 1: Single Translation (Hindi → Marathi)")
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
    print(f"Time:   {elapsed:.2f}s")
    print()


def test_threaded_hindi_to_marathi(base_url: str):
    """Test 10-thread concurrent translation: Hindi → Marathi."""
    print("=" * 70)
    print("TEST 2: 10-Thread Concurrent Translation (Hindi → Marathi)")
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


def test_threaded_sanskrit_to_hindi(base_url: str):
    """Test 10-thread concurrent translation: Sanskrit → Hindi."""
    print("=" * 70)
    print("TEST 3: 10-Thread Concurrent Translation (Sanskrit → Hindi)")
    print("=" * 70)

    sanskrit_sentences = [
        "अहं विद्यार्थी अस्मि।",
        "सूर्यः पूर्वदिशायाम् उदेति।",
        "गङ्गा नदी पवित्रा अस्ति।",
        "विद्या सर्वोत्तमं धनम् अस्ति।",
        "भारतं महान् देशः अस्ति।",
        "वृक्षाः प्राणवायुं ददति।",
        "जलं जीवनस्य आधारः अस्ति।",
        "सत्यमेव जयते।",
        "अहिंसा परमो धर्मः।",
        "वसुधैव कुटुम्बकम्।",
    ]

    payload = {
        "sentences": sanskrit_sentences,
        "src_lang": "san_Deva",
        "tgt_lang": "hin_Deva",
    }

    start = time.perf_counter()
    result = make_request(f"{base_url}/translate/threaded", payload)
    elapsed = time.perf_counter() - start

    print(f"Total sentences:  {result['total_sentences']}")
    print(f"Threads used:     {result['num_threads']}")
    print(f"Total time:       {result['total_time_seconds']}s")
    print(f"Avg per sentence: {result['avg_time_per_sentence']}s")
    print()

    for t in result["translations"]:
        print(f"  [{t['thread']}] ({t['time_seconds']}s)")
        print(f"    Sanskrit: {t['source']}")
        print(f"    Hindi:    {t['translation']}")
        print()

    if result.get("errors"):
        print(f"  ERRORS: {result['errors']}")
    print()


def test_parallel_http_requests(base_url: str):
    """
    Fire 10 SEPARATE HTTP requests in parallel using 10 threads.
    This tests the server's ability to handle concurrent connections.
    """
    print("=" * 70)
    print("TEST 4: 10 Parallel HTTP Requests (Hindi → Marathi)")
    print("=" * 70)

    sentences = [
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

    def fire_single_request(idx, sentence):
        """Send one translate request and return result with timing."""
        payload = {
            "text": sentence,
            "src_lang": "hin_Deva",
            "tgt_lang": "mar_Deva",
        }
        t0 = time.perf_counter()
        result = make_request(f"{base_url}/translate", payload)
        t1 = time.perf_counter()
        return {
            "index": idx,
            "source": sentence,
            "translation": result["translation"],
            "client_time": round(t1 - t0, 3),
            "server_time": result["time_seconds"],
        }

    start = time.perf_counter()

    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {
            pool.submit(fire_single_request, i, s): i
            for i, s in enumerate(sentences)
        }
        results = []
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except Exception as e:
                print(f"  ✗ Request failed: {e}")

    total_time = time.perf_counter() - start
    results.sort(key=lambda r: r["index"])

    print(f"Total parallel requests: {len(sentences)}")
    print(f"Total wall-clock time:   {total_time:.2f}s")
    print(f"Throughput:              {len(sentences) / total_time:.2f} sentences/sec")
    print()

    for r in results:
        print(f"  [req-{r['index']}] client={r['client_time']}s server={r['server_time']}s")
        print(f"    Hindi:   {r['source']}")
        print(f"    Marathi: {r['translation']}")
        print()


def main():
    parser = argparse.ArgumentParser(description="IndicTrans2 10-Thread Test Script")
    parser.add_argument("--host", default="localhost", help="Server host (default: localhost)")
    parser.add_argument("--port", default=8000, type=int, help="Server port (default: 8000)")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    print(f"\n🔗 Target server: {base_url}\n")

    if not test_health(base_url):
        return

    test_single_translate(base_url)
    test_threaded_hindi_to_marathi(base_url)
    test_threaded_sanskrit_to_hindi(base_url)
    test_parallel_http_requests(base_url)

    print("=" * 70)
    print("ALL TESTS COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
