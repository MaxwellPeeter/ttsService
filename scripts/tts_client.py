#!/usr/bin/env python3
"""
TTS SSE 客户端示例：请求 /tts/sse 端点，流式接收并实时播放。

用法:
    pip install requests sounddevice numpy
    python scripts/tts_client.py  --text "こんにちは、今日はいい天気ですね。" --lang j

    # 自定义 server + request-ID
    python scripts/tts_client.py --host 10.130.200.132 --port 8765 \
        --text "你好世界" --lang z --voice zf_xiaoxiao --speed 1.2 \
        --request-id trace-001
"""

import argparse
import base64
import io
import json
import sys
import time
import wave

import requests
import numpy as np

SAMPLE_RATE = 24000


def main():
    parser = argparse.ArgumentParser(description="TTS SSE 流式客户端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--text", required=True, help="要合成的文本")
    parser.add_argument("--lang", default="a", help="语种代码 (a/b/z/j/...)")
    parser.add_argument("--voice", default=None, help="音色 (不填用默认)")
    parser.add_argument("--speed", type=float, default=1.0, help="语速 0.5-2.0")
    parser.add_argument("--request-id", default=None, help="自定义请求 ID")
    parser.add_argument("--save-dir", default=None, help="保存 WAV chunk 的目录 (不填不保存)")
    parser.add_argument("--no-play", action="store_true", help="不播放，仅接收")
    parser.add_argument("--timeout", type=int, default=120, help="请求超时秒数")
    args = parser.parse_args()

    url = f"http://{args.host}:{args.port}/tts/sse"
    headers = {"Content-Type": "application/json"}
    if args.request_id:
        headers["X-Request-ID"] = args.request_id

    body = {
        "text": args.text,
        "lang": args.lang,
        "speed": args.speed,
    }
    if args.voice:
        body["voice"] = args.voice

    print(f"▶ 请求: POST {url}")
    print(f"  文本: {args.text[:60]}{'...' if len(args.text) > 60 else ''}")
    print(f"  语种: {args.lang}  音色: {args.voice or '(默认)'}  语速: {args.speed}")
    if args.request_id:
        print(f"  Request-ID: {args.request_id}")
    print()

    # ---- SSE 接收 + 播放 ----
    player = AudioPlayer(sample_rate=SAMPLE_RATE) if not args.no_play else None
    chunk_index = 0
    total_duration = 0.0
    start_time = time.perf_counter()
    first_chunk_time = None

    try:
        with requests.post(url, json=body, headers=headers, stream=True,
                           timeout=args.timeout) as resp:
            if resp.status_code != 200:
                print(f"✗ HTTP {resp.status_code}: {resp.text[:200]}")
                sys.exit(1)

            print(f"✓ 连接成功 (HTTP {resp.status_code})，开始接收...\n")

            for line in resp.iter_lines(decode_unicode=True):
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:]  # strip "data: "
                if data_str == "[DONE]":
                    break

                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if "error" in chunk:
                    print(f"✗ 服务端错误: {chunk['error']}")
                    sys.exit(1)

                chunk_index += 1
                if first_chunk_time is None:
                    first_chunk_time = time.perf_counter()
                    ttfb = (first_chunk_time - start_time) * 1000
                    print(f"  首包延迟 (TTFB): {ttfb:.0f}ms")

                # 解码 + 播放
                audio = decode_wav_chunk(chunk.get("audio_b64", ""))
                chunk_dur = chunk.get("duration", 0) or (len(audio) / SAMPLE_RATE if len(audio) > 0 else 0)
                total_duration += chunk_dur

                print(f"  Chunk {chunk_index:02d}: "
                      f"\"{chunk.get('graphemes', '')[:30]}\" "
                      f"→ {chunk_dur:.2f}s")

                if player:
                    player.enqueue(audio)

                if args.save_dir:
                    import os
                    path = os.path.join(args.save_dir, f"chunk_{chunk_index:03d}.wav")
                    save_wav(path, audio, SAMPLE_RATE)

    except requests.exceptions.ConnectionError:
        print(f"✗ 无法连接 {url}，请确保服务已启动")
        sys.exit(1)
    except requests.exceptions.Timeout:
        print(f"✗ 请求超时 ({args.timeout}s)")
        sys.exit(1)

    elapsed = (time.perf_counter() - start_time)
    print(f"\n✓ 完成: {chunk_index} chunks, {total_duration:.1f}s 音频, "
          f"耗时 {elapsed:.1f}s, RTF={elapsed/max(total_duration,0.01):.2f}x")

    if player:
        player.drain()
    if player:
        player.close()


# ============================================================
# Audio playback helpers
# ============================================================

class AudioPlayer:
    """Real-time audio playback queue via sounddevice."""

    def __init__(self, sample_rate=24000):
        self._sr = sample_rate
        self._queue = []
        import sounddevice as sd
        self._sd = sd
        self._stream = sd.OutputStream(
            samplerate=sample_rate, channels=1, dtype="float32",
            blocksize=1024, callback=self._callback,
        )
        self._stream.start()

    def _callback(self, outdata, frames, _time, status):
        if status:
            print(f"  ⚠ audio status: {status}", file=sys.stderr)
        needed = frames
        if self._queue:
            buf = self._queue[0]
            if len(buf) >= needed:
                outdata[:, 0] = buf[:needed]
                self._queue[0] = buf[needed:]
            else:
                outdata[:len(buf), 0] = buf
                outdata[len(buf):, 0] = 0.0
                self._queue.pop(0)
        else:
            outdata.fill(0.0)

    def enqueue(self, audio: np.ndarray):
        self._queue.append(audio.astype(np.float32).copy())

    def drain(self):
        while self._queue:
            time.sleep(0.05)

    def close(self):
        self._stream.stop()
        self._stream.close()


def decode_wav_chunk(b64_data: str) -> np.ndarray:
    """Decode base64-encoded WAV bytes to float32 numpy array."""
    if not b64_data:
        return np.array([], dtype=np.float32)
    raw = base64.b64decode(b64_data)
    with wave.open(io.BytesIO(raw), "rb") as wf:
        n_frames = wf.getnframes()
        audio_int16 = np.frombuffer(wf.readframes(n_frames), dtype=np.int16)
    return audio_int16.astype(np.float32) / 32767.0


def save_wav(path: str, audio: np.ndarray, sr: int):
    """Save float32 audio as WAV file."""
    audio_int16 = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(audio_int16.tobytes())


if __name__ == "__main__":
    main()
