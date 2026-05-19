# TTS Service

统一文本转语音（TTS）API 服务平台，通过抽象引擎接口对接各类 TTS 引擎（开源/闭源），对外提供标准化的 RESTful API 服务。

## 设计理念

```
                    ┌──────────────────────────────────┐
  HTTP Clients      │       tts-service (本项目)        │
  ──POST /tts──►    │  ┌─────────────────────────────┐ │
  ──GET  /voices─►  │  │        EngineRegistry       │ │   ┌──────────────┐
                    │  │  register / get / default   │ │   │ Kokoro-82M   │
                    │  └─────────────┬───────────────┘ │   │ (开源, 离线)  │
                    │                │                 │   └──────────────┘
                    │    ┌───────────┼───────────┐     │   ┌──────────────┐
                    │    ▼           ▼           ▼     │   │ XTTS / Coqui │
                    │  ┌──────┐  ┌─────────┐  ┌──────┐ │   │ (计划接入)    │
                    │  │Kokoro│  │ Future  │  │Future│ │   └──────────────┘
                    │  │Engine│  │ Engine  │  │Engine│ │   ┌──────────────┐
                    │  └──────┘  └─────────┘  └──────┘ │   │ 闭源云 TTS    │
                    └──────────────────────────────────┘   │ (计划接入)    │
                                                           └──────────────┘
```

- **引擎无关**：通过 `BaseTTSEngine` 抽象接口解耦，新引擎只需实现 7 个方法即可接入
- **统一 API**：所有引擎对外暴露相同的 HTTP 端点，调用方无需感知后端切换
- **Web UI**：内置 Web 界面，浏览器打开即用，支持流式合成 + 实时播放
- **离线支持**：支持本地模型文件加载，适配无外网的生产环境
- **可扩展**：引擎注册表支持运行时注册，配置驱动发现

## 已接入引擎

| 引擎 | 类型 | 聚焦语种 | 部署方式 | 验收 |
|------|------|:----:|:----:|----------|
| **Kokoro-82M** | 开源本地 | 🇨🇳 中 · 🇬🇧 英 · 🇯🇵 日 | GPU (CUDA) / CPU | ✅ v1.0-rc1 |
| _更多引擎接入中..._ |

## 已支持语种（聚焦中文/英语/日语）

| 代码 | 语言 | 默认音色 | 可用音色 | 验收状态 |
|:----:|------|----------|----------|:--------:|
| `a` | 美式英语 | af_heart | 18 女声 + 9 男声 | ✅ |
| `b` | 英式英语 | bf_emma | 4 女声 + 4 男声 | ✅ |
| `z` | 中文普通话 | zf_xiaoxiao | 4 女声 + 4 男声 | ✅ |
| `j` | 日语 | jf_alpha | 4 女声 + 1 男声 | ✅ |
| _e/f/h/i/p_ | _西班牙/法/印地/意/葡_ | — | — | ⏸️ 待验收 |

> 当前阶段聚焦中英日三语种的合成质量与性能验收。其余语种引擎已支持但尚未进行系统化评测。详见 [验收报告](tests/acceptance/ACCEPTANCE_REPORT_v1.0.json)。

## 快速开始

```bash
conda activate myenv1
cd /home/machenglong/experiments/ttsService

# 启动服务
PYTHONPATH=src TTS_ENGINE=kokoro TTS_LANGUAGES=a,b,z,j \
  CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE=/home/machenglong/data/tts_models HF_HUB_OFFLINE=1 \
  python -m uvicorn tts_service.server:app --host 0.0.0.0 --port 8765

# 合成测试 — 中英日三语种
CUDA_VISIBLE_DEVICES=0 python scripts/demo_synthesis.py --text "Hello world, this is a test." --lang a
CUDA_VISIBLE_DEVICES=0 python scripts/demo_synthesis.py --text "欢迎使用语音合成服务系统。" --lang z --voice zf_xiaoxiao
CUDA_VISIBLE_DEVICES=0 python scripts/demo_synthesis.py --text "こんにちは、今日はいい天気ですね。" --lang j --voice jf_alpha
```

### curl 快速验证

```bash
# 中文合成
curl -X POST http://localhost:8765/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"你好世界","lang":"z"}' -o zh.wav

# 英语合成
curl -X POST http://localhost:8765/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello world","lang":"a"}' -o en.wav

# 日语合成
curl -X POST http://localhost:8765/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"こんにちは","lang":"j"}' -o ja.wav
```

## API 端点

| 方法 | 路径 | 功能 |
|------|------|------|
| `GET` | `/ui` | Web 界面 (流式合成 + 实时播放) |
| `GET` | `/health` | 健康检查 |
| `GET` | `/engines` | 已注册引擎列表与元信息 |
| `GET` | `/voices` | 默认引擎可用音色 |
| `POST` | `/tts` | 单次合成 (返回完整 WAV) |
| `POST` | `/tts/stream` | 流式合成 (PCM 逐 chunk) |
| `POST` | `/tts/sse` | 流式合成 (SSE + base64 WAV) |

详见 [API 参考](docs/api.md)。

## Web UI

启动服务后，浏览器访问 `/ui` 即可使用 Web 界面：

- 输入文本，选择语种/音色/语速
- 点击"合成播放"，流式合成并**实时播放**（首字延迟 ~300ms）
- 进度条 + 片段详情实时显示

## 项目结构

```
tts-service/
├── README.md
│
├── config/
│   └── config.yaml                # 服务 + 引擎 + 日志 + 缓存配置
│
├── static/                        # Web UI
│   ├── index.html
│   ├── app.js
│   └── style.css
│
├── scripts/
│   ├── demo_synthesis.py          # 合成演示
│   └── batch_synthesize.py        # 批量合成 (验收测试用)
│
├── src/tts_service/               # 源代码 (src-layout)
│   ├── server.py                  # FastAPI 入口
│   ├── settings.py                # 配置加载
│   ├── schemas.py                 # Pydantic 模型
│   ├── service.py                 # 服务编排 (引擎 + 缓存生命周期)
│   ├── cache/
│   │   ├── base.py                # BaseCache 抽象接口
│   │   └── redis_cache.py         # Redis 缓存实现 (model_digest 自动失效)
│   ├── engines/
│   │   ├── base.py                # BaseTTSEngine 抽象接口
│   │   ├── kokoro.py              # Kokoro-82M 适配器
│   │   └── registry.py            # EngineRegistry 注册表
│   └── utils/
│       └── logging.py             # 日志 (console + 文件轮转)
│
├── tests/
│   ├── conftest.py
│   ├── test_api.py                # API 端点 (68 tests)
│   ├── test_config.py
│   ├── test_models.py
│   ├── test_tts_engine.py
│   ├── unit/ integration/ smoke/
│   └── acceptance/                # 日语验收 (16 tests + report)
│
├── docs/                          # 文档
│   ├── deployment.md / api.md / architecture.md
│   ├── operations.md / adding-engine.md
│
├── docker/
└── output/
```

## 如何接入新引擎

```python
# 1. 实现 BaseTTSEngine 接口
from tts_service.engines.base import BaseTTSEngine, SynthesisResult

class MyEngine(BaseTTSEngine):
    def load(self) -> None: ...
    def unload(self) -> None: ...
    def synthesize(self, text, lang_code, voice, speed) -> Generator[SynthesisResult]: ...
    def get_voices(self) -> dict: ...
    def get_languages(self) -> list: ...
    def get_meta(self) -> EngineMeta: ...
    def get_status(self) -> dict: ...

# 2. 注册到 EngineRegistry
from tts_service.engines.registry import registry
registry.register("my_engine", MyEngine())

# 3. 在 config/config.yaml 中添加配置段 (可选)
# engines:
#   my_engine:
#     type: my_engine
#     model_path: /path/to/model
```

详见 [引擎接入指南](docs/adding-engine.md)。

## 文档索引

| 文档 | 面向读者 | 内容 |
|------|----------|------|
| [部署指南](docs/deployment.md) | 运维 | 环境要求、安装、配置、systemd/Docker |
| [API 参考](docs/api.md) | 调用方 | 端点详解、curl 示例、错误码 |
| [架构设计](docs/architecture.md) | 开发者 | 系统架构、数据流、设计决策 |
| [运维手册](docs/operations.md) | 运维 | 启停、监控、排障、备份 |
| [引擎接入](docs/adding-engine.md) | 扩展开发者 | 接口详解、最小模板、注册步骤 |

## 运行测试

```bash
conda activate myenv1
python -m pytest tests/ -v                        # 68 单元+集成测试

# 验收测试 (日语, 需 GPU)
CUDA_VISIBLE_DEVICES=0 pytest tests/acceptance/ -v -k "not slow"          # 16 稳定性/性能/鲁棒性
CUDA_VISIBLE_DEVICES=0 pytest tests/acceptance/test_quality_objective.py  # 客观质量 (需 additional deps)

# 压测
locust -f tests/acceptance/locustfile.py --host=http://localhost:8765
```
