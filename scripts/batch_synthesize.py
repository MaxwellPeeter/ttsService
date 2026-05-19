#!/usr/bin/env python3
"""批量合成日语测试集，输出 WAV 文件 + 元信息。

用法:
    conda activate myenv1
    python scripts/batch_synthesize.py \
        --input tests/acceptance/test_data/ja_test_sentences.json \
        --voice jf_alpha \
        --output-dir output/acceptance/
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main():
    parser = argparse.ArgumentParser(description="Batch TTS synthesis for acceptance testing")
    parser.add_argument("--input", required=True, help="JSON file with test sentences")
    parser.add_argument("--voice", default="jf_alpha", help="Voice name")
    parser.add_argument("--speed", type=float, default=1.0, help="Speed")
    parser.add_argument("--lang", default="j", help="Language code")
    parser.add_argument("--languages", "-l", default=None, help="Active languages (e.g. a,j,z)")
    parser.add_argument("--output-dir", default="output/acceptance", help="Output directory")
    args = parser.parse_args()

    if args.languages:
        os.environ["TTS_LANGUAGES"] = args.languages

    # settings.py load() sets HF_HUB_CACHE + HF_HUB_OFFLINE from config.yaml
    from tts_service.settings import config  # noqa: F401  triggers config.yaml load
    from tts_service.service import init_service
    from tts_service.engines.registry import registry
    init_service()

    input_path = Path(args.input)
    test_cases = json.loads(input_path.read_text(encoding="utf-8"))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    engine = registry.get_default()
    engine.load()

    results = []
    success = 0
    fail = 0

    print(f"Voice: {args.voice}, Speed: {args.speed}, Total: {len(test_cases)} sentences")

    for i, tc in enumerate(test_cases):
        text = tc["text"]
        tc_id = tc["id"]
        category = tc.get("category", "unknown")

        try:
            start = time.perf_counter()
            audio = engine.synthesize_single(text, lang_code=args.lang, voice=args.voice, speed=args.speed)
            elapsed = time.perf_counter() - start

            wav_bytes = engine.audio_to_wav_bytes(audio)
            duration = len(audio) / 24000

            fname = f"{args.voice}_{tc_id}.wav"
            fpath = output_dir / fname
            fpath.write_bytes(wav_bytes)

            success += 1
            results.append({
                "id": tc_id,
                "text": text[:80],
                "category": category,
                "file": str(fpath),
                "duration_s": round(duration, 3),
                "synthesis_time_s": round(elapsed, 3),
                "rtf": round(elapsed / duration, 3) if duration > 0 else 0,
                "status": "ok",
            })

            print(f"  [{i+1:04d}/{len(test_cases)}] {tc_id} | {duration:.2f}s | RTF={elapsed/duration:.2f}x | OK")

        except Exception as e:
            fail += 1
            results.append({
                "id": tc_id,
                "text": text[:80],
                "category": category,
                "status": "error",
                "error": str(e),
            })
            print(f"  [{i+1:04d}/{len(test_cases)}] {tc_id} | ERROR: {e}")

    # Write metadata
    meta = {
        "voice": args.voice,
        "speed": args.speed,
        "total": len(test_cases),
        "success": success,
        "fail": fail,
        "results": results,
    }
    meta_path = output_dir / "synthesis_results.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"Success: {success}/{len(test_cases)} ({100*success/max(1,len(test_cases)):.1f}%)")
    print(f"Failed:  {fail}/{len(test_cases)}")
    print(f"Output:  {output_dir}")
    print(f"Meta:    {meta_path}")


if __name__ == "__main__":
    main()
