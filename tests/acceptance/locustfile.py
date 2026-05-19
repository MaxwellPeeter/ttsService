"""
Locust 压力测试脚本 — 日语 TTS 并发性能 (P3)

用法:
    # 启动 TTS 服务后:
    locust -f tests/acceptance/locustfile.py --host=http://localhost:8765
    # 然后在 http://localhost:8089 配置用户数、孵化率

    # 无 UI 模式:
    locust -f tests/acceptance/locustfile.py \
        --host=http://localhost:8765 \
        --users=5 --spawn-rate=2 --run-time=5m --headless \
        --csv=output/locust_results
"""

from locust import HttpUser, task, between


class JapaneseTTSUser(HttpUser):
    """模拟日语 TTS 请求的并发用户"""

    wait_time = between(0.5, 2.0)  # 随机等待 0.5-2s

    @task(3)  # 短句权重高
    def short_sentence(self):
        self.client.post("/tts", json={
            "text": "こんにちは。",
            "lang": "j",
            "voice": "jf_alpha",
            "speed": 1.0,
        }, timeout=30)

    @task(2)
    def medium_sentence(self):
        self.client.post("/tts", json={
            "text": "明日の会議は午後三時から第一会議室で行われます。",
            "lang": "j",
            "voice": "jf_alpha",
            "speed": 1.0,
        }, timeout=30)

    @task(1)
    def long_sentence(self):
        self.client.post("/tts", json={
            "text": "人工知能技術の急速な発展により、私たちの日常生活や仕事のスタイルは大きく変化しています。特に自然言語処理と音声合成の分野では、深層学習を用いたモデルが従来のルールベースのシステムを大きく上回る性能を達成しています。",
            "lang": "j",
            "voice": "jf_alpha",
            "speed": 1.0,
        }, timeout=60)
