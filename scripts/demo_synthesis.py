#!/usr/bin/env python3
"""
TTS 合成功能测试脚本。
- 单次合成：返回完整 WAV 文件
- 流式合成：逐 chunk 返回
- API 调用：通过 HTTP 请求测试服务端点

用法：
    conda activate myenv1
    python scripts/demo_synthesis.py
    python scripts/demo_synthesis.py --languages a,b,z,j
    python scripts/demo_synthesis.py --api   # 同时测试 API 端点（需先启动服务）
    python scripts/demo_synthesis.py --text "你好世界" --lang z --voice zf_xiaoxiao
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

OUTPUT_DIR = Path(__file__).parent.parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_RATE = 24000


def _init_engine(languages: list | None = None):
    """Initialize engine via service layer (respects TTS_LANGUAGES env var)."""
    if languages:
        os.environ["TTS_LANGUAGES"] = ",".join(languages)
    # settings.py load() sets HF_HUB_CACHE + HF_HUB_OFFLINE from config.yaml
    from tts_service.settings import config  # noqa: F401  triggers config.yaml load
    from tts_service.service import init_service
    from tts_service.engines.registry import registry
    init_service()
    eng = registry.get_default()
    eng.load()
    return eng


# ============================================================
# 本地引擎测试（直接调用）
# ============================================================

def test_single_synthesis(text: str, lang: str, voice: str, speed: float, languages: list | None = None) -> str:
    """单次合成：生成完整 WAV 文件。"""
    print(f"\n{'='*60}")
    print(f"[单次合成] text='{text}' lang={lang} voice={voice} speed={speed}")
    print(f"{'='*60}")

    engine = _init_engine(languages)
    print(f"设备: {engine.device}")
    print(f"语种: {engine.get_languages()}")

    start = time.time()
    audio = engine.synthesize_single(text, lang_code=lang, voice=voice, speed=speed)
    elapsed = time.time() - start

    duration = len(audio) / SAMPLE_RATE
    wav_bytes = engine.audio_to_wav_bytes(audio)

    filename = f"single_{lang}_{voice}_{int(time.time())}.wav"
    filepath = OUTPUT_DIR / filename
    with open(filepath, "wb") as f:
        f.write(wav_bytes)

    print(f"✓ 合成完成!")
    print(f"  文件: {filepath}")
    print(f"  音频时长: {duration:.2f}s")
    print(f"  合成耗时: {elapsed:.2f}s")
    print(f"  实时率 (RTF): {elapsed/duration:.2f}x")
    print(f"  文件大小: {len(wav_bytes)} bytes")

    # 播放提示
    print(f"\n  播放命令: aplay {filepath}  # Linux")
    print(f"            afplay {filepath} # macOS")

    return str(filepath)


def test_streaming_synthesis(text: str, lang: str, voice: str, speed: float, languages: list | None = None) -> list:
    """流式合成：逐 chunk 生成 WAV 文件。"""
    print(f"\n{'='*60}")
    print(f"[流式合成] text='{text}' lang={lang} voice={voice} speed={speed}")
    print(f"{'='*60}")

    engine = _init_engine(languages)
    print(f"设备: {engine.device}")

    chunk_files = []
    total_samples = 0
    all_audio = []
    chunk_index = 0
    start = time.time()

    for result in engine.synthesize(
        text=text, lang_code=lang, voice=voice, speed=speed
    ):
        chunk_duration = len(result.audio) / SAMPLE_RATE
        wav_bytes = engine.audio_to_wav_bytes(result.audio)

        filename = f"stream_{lang}_{voice}_chunk{chunk_index}_{int(time.time())}.wav"
        filepath = OUTPUT_DIR / filename
        with open(filepath, "wb") as f:
            f.write(wav_bytes)

        chunk_files.append(str(filepath))
        all_audio.append(result.audio)
        total_samples += len(result.audio)

        print(f"  Chunk {chunk_index}: graphemes='{result.graphemes[:40]}...' "
              f"phonemes='{result.phonemes[:40]}...' "
              f"duration={chunk_duration:.2f}s")

        chunk_index += 1

    elapsed = time.time() - start
    total_duration = total_samples / SAMPLE_RATE if total_samples > 0 else 0

    # 合并所有 chunk 成一个完整文件
    if all_audio:
        merged = np.concatenate(all_audio)
        merged_wav = engine.audio_to_wav_bytes(merged)
        merged_filename = f"stream_{lang}_{voice}_merged_{int(time.time())}.wav"
        merged_path = OUTPUT_DIR / merged_filename
        with open(merged_path, "wb") as f:
            f.write(merged_wav)
        chunk_files.append(str(merged_path))

    print(f"✓ 流式合成完成!")
    print(f"  Chunk 数: {chunk_index}")
    print(f"  总音频时长: {total_duration:.2f}s")
    print(f"  合成耗时: {elapsed:.2f}s")
    print(f"  实时率 (RTF): {elapsed/total_duration:.2f}x" if total_duration > 0 else "")
    print(f"  合并文件: {merged_path}" if all_audio else "")

    return chunk_files


# ============================================================
# API 测试（HTTP 请求）
# ============================================================

def test_api_single(host: str, port: int, text: str, lang: str, voice: str, speed: float):
    """通过 HTTP API 测试单次合成。"""
    import urllib.request
    import urllib.error

    print(f"\n{'='*60}")
    print(f"[API 单次合成] {host}:{port}")
    print(f"{'='*60}")

    url = f"http://{host}:{port}/tts"
    payload = json.dumps({
        "text": text,
        "lang": lang,
        "voice": voice,
        "speed": speed,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        start = time.time()
        with urllib.request.urlopen(req, timeout=120) as resp:
            wav_data = resp.read()
            elapsed = time.time() - start

            filename = f"api_single_{lang}_{voice}_{int(time.time())}.wav"
            filepath = OUTPUT_DIR / filename
            with open(filepath, "wb") as f:
                f.write(wav_data)

            duration = resp.headers.get("X-Audio-Duration", "N/A")
            rtf = resp.headers.get("X-RTF", "N/A")

            print(f"✓ API 调用成功!")
            print(f"  状态码: {resp.status}")
            print(f"  文件: {filepath}")
            print(f"  音频时长: {duration}s")
            print(f"  请求耗时: {elapsed:.2f}s")
            print(f"  实时率: {rtf}x")
            print(f"  文件大小: {len(wav_data)} bytes")

    except urllib.error.URLError as e:
        print(f"✗ API 调用失败: {e}")
        print(f"  请确保服务已启动: bash run.sh")
    except Exception as e:
        print(f"✗ 错误: {e}")


def test_api_sse(host: str, port: int, text: str, lang: str, voice: str, speed: float):
    """通过 HTTP API 测试 SSE 流式合成。"""
    import urllib.request
    import urllib.error

    print(f"\n{'='*60}")
    print(f"[API SSE 流式] {host}:{port}")
    print(f"{'='*60}")

    url = f"http://{host}:{port}/tts/sse"
    payload = json.dumps({
        "text": text,
        "lang": lang,
        "voice": voice,
        "speed": speed,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        start = time.time()
        chunk_count = 0
        with urllib.request.urlopen(req, timeout=120) as resp:
            print(f"  状态码: {resp.status}")
            print(f"  Content-Type: {resp.headers.get('Content-Type')}")

            for line in resp:
                line = line.decode("utf-8").strip()
                if line.startswith("data: ") and line != "data: [DONE]":
                    data = json.loads(line[6:])
                    chunk_count += 1
                    audio_b64 = data.get("audio_b64", "")
                    duration = data.get("duration", 0)
                    graphemes = data.get("graphemes", "")
                    print(f"  Chunk {chunk_count}: graphemes='{graphemes}' duration={duration:.2f}s audio_b64_len={len(audio_b64)}")

        elapsed = time.time() - start
        print(f"✓ SSE 流式完成!")
        print(f"  总 Chunk 数: {chunk_count}")
        print(f"  耗时: {elapsed:.2f}s")

    except urllib.error.URLError as e:
        print(f"✗ API 调用失败: {e}")
        print(f"  请确保服务已启动: bash run.sh")
    except Exception as e:
        print(f"✗ 错误: {e}")


# ============================================================
# 音色探索
# ============================================================

def list_available_voices():
    """列出当前语种的可用音色。"""
    from tts_service.settings import config as app_config
    print("\n可用音色:")
    for lang_code, voices in app_config.available_voices.items():
        from tts_service.engines.kokoro import LANG_NAMES
        lang_name = LANG_NAMES.get(lang_code, lang_code)
        print(f"  [{lang_code}] {lang_name}:")
        for v in voices:
            is_default = " (默认)" if app_config.default_voices.get(lang_code) == v else ""
            print(f"    - {v}{is_default}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="TTS 合成功能测试")
    parser.add_argument("--text", default="Hello world", help="要合成的文本")
    parser.add_argument("--lang", default="a", help="语种代码")
    parser.add_argument("--voice", default=None, help="音色名称")
    parser.add_argument("--speed", type=float, default=1.0, help="语速 (0.5-2.0)")
    parser.add_argument("--languages", "-l", default=None, help="激活的语种，逗号分隔 (如 a,b,z,j)")
    parser.add_argument("--api", action="store_true", help="同时测试 HTTP API")
    parser.add_argument("--host", default="127.0.0.1", help="API 主机地址")
    parser.add_argument("--port", type=int, default=8765, help="API 端口")
    parser.add_argument("--list-voices", action="store_true", help="列出所有可用音色")
    parser.add_argument("--no-stream", action="store_true", help="跳过流式合成测试")
    args = parser.parse_args()

    languages = None
    if args.languages:
        languages = [lc.strip() for lc in args.languages.split(",") if lc.strip()]

    print("=" * 60)
    print("  TTS 合成功能测试")
    print("=" * 60)
    print(f"  输出目录: {OUTPUT_DIR}")
    if languages:
        print(f"  激活语种: {languages}")

    if args.list_voices:
        list_available_voices()
        return

    # 确定音色
    voice = args.voice
    if voice is None:
        from tts_service.settings import config as app_config
        voice = app_config.default_voices.get(args.lang)
        if not voice:
            print(f"错误: 语种 '{args.lang}' 无默认音色，请通过 --voice 指定")
            sys.exit(1)

    # 1) 单次合成 - 本地引擎
    single_file = test_single_synthesis(args.text, args.lang, voice, args.speed, languages)

    # 2) 流式合成 - 本地引擎
    if not args.no_stream:
        stream_files = test_streaming_synthesis(args.text, args.lang, voice, args.speed, languages)

    # 3) API 测试（可选）
    if args.api:
        test_api_single(args.host, args.port, args.text, args.lang, voice, args.speed)
        test_api_sse(args.host, args.port, args.text, args.lang, voice, args.speed)

    print(f"\n{'='*60}")
    print(f"  所有测试完成! 音频文件保存在: {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
