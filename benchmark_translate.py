"""
IndicTrans2 — Benchmark: Loop Translation from tranlatetests.json
Reads segments, translates English → Hindi → Marathi in a loop.
Measures: tokens (word count), time per segment, total time.
Prints translations side-by-side for contextual correctness review.

Usage:
    python benchmark_translate.py                          # default: localhost:8000
    python benchmark_translate.py --host 100.27.225.230    # EC2 IP
"""

import argparse
import json
import time
import sys
from urllib.request import Request, urlopen


def translate(base_url: str, text: str, src_lang: str, tgt_lang: str) -> dict:
    """Call the /translate API and return the full response."""
    payload = json.dumps({
        "text": text,
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
    }).encode("utf-8")
    req = Request(
        f"{base_url}/translate",
        data=payload,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    with urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(text: str) -> dict:
    """Count words and characters as token proxies."""
    words = text.split()
    return {
        "words": len(words),
        "chars": len(text),
    }


def main():
    parser = argparse.ArgumentParser(description="IndicTrans2 Benchmark — Loop Translation")
    parser.add_argument("--host", default="localhost", help="Server host")
    parser.add_argument("--port", default=8000, type=int, help="Server port")
    parser.add_argument("--json-file", default="tranlatetests.json", help="Path to test JSON")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"

    # ── Load test data ──────────────────────────────────────────────────
    with open(args.json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    segments = data.get("segments", [])
    # Filter: only speaking segments with non-empty English transcription
    speaking_segments = [
        seg for seg in segments
        if seg.get("transcription", "").strip()
    ]

    if not speaking_segments:
        print("❌ No segments with transcription found in the JSON.")
        sys.exit(1)

    print(f"\n🔗 Target server: {base_url}")
    print(f"📄 Test file: {args.json_file}")
    print(f"📊 Total segments: {len(segments)} | Speaking with text: {len(speaking_segments)}")
    print("=" * 90)

    # ── Accumulators ────────────────────────────────────────────────────
    results = []
    total_en_hi_time = 0.0
    total_hi_mr_time = 0.0
    total_en_tokens = 0
    total_hi_tokens = 0
    total_mr_tokens = 0

    # ── Loop through each segment ──────────────────────────────────────
    for i, seg in enumerate(speaking_segments):
        seg_id = seg.get("segment_id", i)
        english_text = seg["transcription"].strip()
        en_tokens = count_tokens(english_text)

        print(f"\n{'─' * 90}")
        print(f"  SEGMENT {seg_id}  |  Duration: {seg.get('duration', '?')}s")
        print(f"{'─' * 90}")
        print(f"  🇬🇧 English ({en_tokens['words']} words, {en_tokens['chars']} chars):")
        print(f"     {english_text}")

        # ── Step 1: English → Hindi ────────────────────────────────────
        try:
            t0 = time.perf_counter()
            en_hi_result = translate(base_url, english_text, "eng_Latn", "hin_Deva")
            en_hi_time = time.perf_counter() - t0

            hindi_text = en_hi_result["translation"]
            hi_tokens = count_tokens(hindi_text)
            server_time_en_hi = en_hi_result.get("time_seconds", 0)

            print(f"\n  🇮🇳 Hindi ({hi_tokens['words']} words, {hi_tokens['chars']} chars)  "
                  f"⏱ {en_hi_time:.2f}s (server: {server_time_en_hi}s)  "
                  f"📦 model: {en_hi_result.get('model', '?')}")
            print(f"     {hindi_text}")
        except Exception as e:
            print(f"\n  ❌ English→Hindi FAILED: {e}")
            hindi_text = ""
            hi_tokens = {"words": 0, "chars": 0}
            en_hi_time = 0
            server_time_en_hi = 0

        # ── Step 2: Hindi → Marathi ────────────────────────────────────
        if hindi_text:
            try:
                t0 = time.perf_counter()
                hi_mr_result = translate(base_url, hindi_text, "hin_Deva", "mar_Deva")
                hi_mr_time = time.perf_counter() - t0

                marathi_text = hi_mr_result["translation"]
                mr_tokens = count_tokens(marathi_text)
                server_time_hi_mr = hi_mr_result.get("time_seconds", 0)

                print(f"\n  🇮🇳 Marathi ({mr_tokens['words']} words, {mr_tokens['chars']} chars)  "
                      f"⏱ {hi_mr_time:.2f}s (server: {server_time_hi_mr}s)  "
                      f"📦 model: {hi_mr_result.get('model', '?')}")
                print(f"     {marathi_text}")
            except Exception as e:
                print(f"\n  ❌ Hindi→Marathi FAILED: {e}")
                marathi_text = ""
                mr_tokens = {"words": 0, "chars": 0}
                hi_mr_time = 0
                server_time_hi_mr = 0
        else:
            marathi_text = ""
            mr_tokens = {"words": 0, "chars": 0}
            hi_mr_time = 0
            server_time_hi_mr = 0

        # ── Accumulate ─────────────────────────────────────────────────
        total_en_hi_time += en_hi_time
        total_hi_mr_time += hi_mr_time
        total_en_tokens += en_tokens["words"]
        total_hi_tokens += hi_tokens["words"]
        total_mr_tokens += mr_tokens["words"]

        results.append({
            "segment_id": seg_id,
            "duration": seg.get("duration", 0),
            "english": english_text,
            "hindi": hindi_text,
            "marathi": marathi_text,
            "en_words": en_tokens["words"],
            "en_chars": en_tokens["chars"],
            "hi_words": hi_tokens["words"],
            "hi_chars": hi_tokens["chars"],
            "mr_words": mr_tokens["words"],
            "mr_chars": mr_tokens["chars"],
            "en_hi_time": round(en_hi_time, 3),
            "hi_mr_time": round(hi_mr_time, 3),
            "total_time": round(en_hi_time + hi_mr_time, 3),
        })

    # ── Summary ────────────────────────────────────────────────────────
    total_time = total_en_hi_time + total_hi_mr_time

    print(f"\n\n{'=' * 90}")
    print(f"  BENCHMARK SUMMARY")
    print(f"{'=' * 90}")
    print(f"\n  Segments translated:    {len(results)}")
    print(f"\n  ── Token Counts ──")
    print(f"  English (input):        {total_en_tokens} words")
    print(f"  Hindi (intermediate):   {total_hi_tokens} words")
    print(f"  Marathi (final):        {total_mr_tokens} words")
    print(f"\n  ── Timing ──")
    print(f"  English → Hindi:        {total_en_hi_time:.2f}s total")
    print(f"  Hindi → Marathi:        {total_hi_mr_time:.2f}s total")
    print(f"  Total pipeline:         {total_time:.2f}s")
    print(f"  Avg per segment:        {total_time / max(len(results), 1):.2f}s")
    print(f"  Avg EN→HI per segment:  {total_en_hi_time / max(len(results), 1):.2f}s")
    print(f"  Avg HI→MR per segment:  {total_hi_mr_time / max(len(results), 1):.2f}s")

    # ── Per-segment table ──────────────────────────────────────────────
    print(f"\n  ── Per-Segment Breakdown ──")
    print(f"  {'Seg':>4} │ {'EN words':>9} │ {'HI words':>9} │ {'MR words':>9} │ {'EN→HI (s)':>10} │ {'HI→MR (s)':>10} │ {'Total (s)':>10}")
    print(f"  {'─'*4}─┼─{'─'*9}─┼─{'─'*9}─┼─{'─'*9}─┼─{'─'*10}─┼─{'─'*10}─┼─{'─'*10}")
    for r in results:
        print(f"  {r['segment_id']:>4} │ {r['en_words']:>9} │ {r['hi_words']:>9} │ {r['mr_words']:>9} │ {r['en_hi_time']:>10.3f} │ {r['hi_mr_time']:>10.3f} │ {r['total_time']:>10.3f}")

    # ── Contextual Review ──────────────────────────────────────────────
    print(f"\n\n{'=' * 90}")
    print(f"  CONTEXTUAL CORRECTNESS REVIEW")
    print(f"  Compare translations below for accuracy and context preservation.")
    print(f"{'=' * 90}")

    for r in results:
        print(f"\n  ┌─ Segment {r['segment_id']} ─────────────────────────────────")
        print(f"  │ 🇬🇧 EN: {r['english']}")
        print(f"  │ 🇮🇳 HI: {r['hindi']}")
        print(f"  │ 🇮🇳 MR: {r['marathi']}")
        print(f"  └──────────────────────────────────────────────────")

    # ── Save results JSON ──────────────────────────────────────────────
    output_file = "benchmark_results.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump({
            "summary": {
                "segments_translated": len(results),
                "total_en_words": total_en_tokens,
                "total_hi_words": total_hi_tokens,
                "total_mr_words": total_mr_tokens,
                "total_en_hi_time_s": round(total_en_hi_time, 3),
                "total_hi_mr_time_s": round(total_hi_mr_time, 3),
                "total_pipeline_time_s": round(total_time, 3),
                "avg_per_segment_s": round(total_time / max(len(results), 1), 3),
            },
            "segments": results,
        }, f, ensure_ascii=False, indent=2)

    print(f"\n  📁 Results saved to: {output_file}")
    print(f"{'=' * 90}\n")


if __name__ == "__main__":
    main()
