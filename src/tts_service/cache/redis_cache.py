"""Redis-backed synthesis cache with model-aware keying."""

import hashlib
import json
import logging

from .base import BaseCache

_log = logging.getLogger("tts_service.cache.redis")


class RedisCache(BaseCache):
    """Cache synthesis results in Redis.

    Key format: tts:cache:{model_digest}:{text_hash}
    TTL refreshed on hit.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 6379, db: int = 0,
                 ttl: int = 86400):
        import redis
        self._r = redis.Redis(host=host, port=port, db=db, decode_responses=False)
        self._ttl = ttl

    def get(self, model_digest: str, text: str, lang: str, voice: str,
            speed: float) -> bytes | None:
        key = self._key(model_digest, text, lang, voice, speed)
        data = self._r.get(key)
        if data:
            self._r.incr("tts:stats:hits")
            self._r.expire(key, self._ttl)
            _log.debug("Redis GET HIT  key=%s size=%d", key, len(data))
        else:
            self._r.incr("tts:stats:misses")
            _log.debug("Redis GET MISS key=%s", key)
        return data

    def set(self, model_digest: str, text: str, lang: str, voice: str,
            speed: float, wav_bytes: bytes, duration_s: float) -> None:
        key = self._key(model_digest, text, lang, voice, speed)
        _log.debug("Redis SET key=%s size=%d ttl=%ds", key, len(wav_bytes), self._ttl)
        meta = json.dumps({
            "text": text[:120], "lang": lang, "voice": voice, "speed": speed,
            "duration_s": round(duration_s, 2), "size": len(wav_bytes),
        })
        pipe = self._r.pipeline()
        pipe.set(key, wav_bytes, ex=self._ttl)
        pipe.set(f"{key}:meta", meta, ex=self._ttl)
        pipe.execute()

    def stats(self) -> dict:
        hits = int(self._r.get("tts:stats:hits") or 0)
        misses = int(self._r.get("tts:stats:misses") or 0)
        total = hits + misses
        return {
            "hits": hits, "misses": misses, "total": total,
            "hit_rate": f"{hits / max(1, total) * 100:.1f}%" if total else "N/A",
        }

    def close(self) -> None:
        self._r.close()

    @staticmethod
    def _key(model_digest: str, text: str, lang: str, voice: str, speed: float) -> str:
        seed = f"{text}|{lang}|{voice}|{speed}"
        h = hashlib.sha256(seed.encode()).hexdigest()[:16]
        return f"tts:cache:{model_digest}:{h}"
