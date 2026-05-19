#!/usr/bin/env python3
"""生成日语 TTS 验收 HTML 报告。

用法:
    python tests/acceptance/generate_report.py --output-dir output/acceptance
"""

import json
import statistics
import sys
from datetime import datetime
from pathlib import Path


def generate_report(output_dir: str = "output/acceptance"):
    out = Path(output_dir)
    meta_file = out / "synthesis_results.json"

    if not meta_file.exists():
        print(f"ERROR: {meta_file} not found. Run scripts/batch_synthesize.py first.")
        sys.exit(1)

    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    results = meta["results"]

    # Compute summary stats
    ok_results = [r for r in results if r["status"] == "ok"]
    durations = [r["duration_s"] for r in ok_results]
    rtfs = [r["rtf"] for r in ok_results if r["rtf"] > 0]
    syn_times = [r["synthesis_time_s"] for r in ok_results]

    report = {
        "title": "日本語 TTS 合成验收报告",
        "generated_at": datetime.now().isoformat(),
        "engine": "kokoro-0.9.4",
        "language": "ja-JP",
        "voice": meta["voice"],
        "test_device": "NVIDIA GPU (CUDA)",
        "synthesis_stability": {
            "total": meta["total"],
            "success": meta["success"],
            "fail": meta["fail"],
            "success_rate": f"{meta['success']/max(1,meta['total'])*100:.1f}%",
            "pass": meta["fail"] == 0,
        },
        "audio_statistics": {
            "avg_duration_s": round(statistics.mean(durations), 2) if durations else 0,
            "median_duration_s": round(statistics.median(durations), 2) if durations else 0,
            "min_duration_s": round(min(durations), 2) if durations else 0,
            "max_duration_s": round(max(durations), 2) if durations else 0,
        },
        "performance": {
            "avg_rtf": round(statistics.mean(rtfs), 3) if rtfs else 0,
            "median_rtf": round(statistics.median(rtfs), 3) if rtfs else 0,
            "avg_synthesis_time_s": round(statistics.mean(syn_times), 3) if syn_times else 0,
        },
        "failed_items": [r for r in results if r["status"] == "error"],
    }

    report_path = out / "acceptance_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Report written to {report_path}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"  日语 TTS 验收报告摘要")
    print(f"{'='*60}")
    print(f"  合成成功率: {report['synthesis_stability']['success_rate']}")
    print(f"  音频时长:    {report['audio_statistics']['avg_duration_s']}s (avg)")
    print(f"  RTF:         {report['performance']['avg_rtf']}x (avg)")
    print(f"  合成耗时:    {report['performance']['avg_synthesis_time_s']}s (avg)")
    if report["failed_items"]:
        print(f"  失败项:      {len(report['failed_items'])}")
        for item in report["failed_items"]:
            print(f"    - {item['id']}: {item.get('error', 'unknown')}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="output/acceptance")
    args = parser.parse_args()
    generate_report(args.output_dir)
