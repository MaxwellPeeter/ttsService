# 架构设计

## 系统架构图

```
                            ┌─────────────────────────────────┐
                            │         HTTP Clients             │
                            │   curl / browser / mobile app    │
                            └──────────────┬──────────────────┘
                                           │
                                           ▼
                            ┌─────────────────────────────────┐
                            │     FastAPI (server.py)          │
                            │  Middleware: RequestID + Logger   │
                            │  /ui  /health  /engines          │
                            │  /voices  /tts  /tts/sse         │
                            └──────────────┬──────────────────┘
                                           │
                            ┌──────────────▼──────────────────┐
                            │      TTSService (service.py)     │
                            │  init / startup / shutdown        │
                            └──────────────┬──────────────────┘
                                           │
                            ┌──────────────▼──────────────────┐
                            │    EngineRegistry (registry.py)   │
                            │  register / get / list / default  │
                            └──────────────┬──────────────────┘
                                           │
                    ┌──────────────────────┼──────────────────────┐
                    │                      │                      │
                    ▼                      ▼                      ▼
          ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
          │  KokoroEngine    │  │  FutureEngine    │  │  FutureEngine    │
          │  (kokoro.py)     │  │  (coqui.py)      │  │  (xtts.py)       │
          │  ┌─────────────┐ │  └─────────────────┘  └─────────────────┘
          │  │ RedisCache  │ │
          │  │ (cache miss │ │
          │  │  → GPU →    │ │
          │  │  cache set) │ │
          │  └─────────────┘ │
          └────────┬────────┘
                   │
    ┌──────────────┼──────────────┐
    │              │              │
    ▼              ▼              ▼
┌────────┐  ┌────────────┐  ┌──────────┐
│ KModel │  │ KPipeline  │  │ Voice    │
│(shared)│  │ (per lang) │  │ Files    │
└────────┘  └────────────┘  │ (.pt)    │
                            └──────────┘
```

## 核心组件

### server.py — FastAPI 入口
- 注册 6 个 HTTP 端点 + Web UI (`/ui`)
- CORS 中间件 + 请求 ID 中间件 + 访问日志中间件
- 启动时通过 `service.startup()` 加载默认引擎
- 所有端点通过 `registry.get_default()` 获取当前引擎

### settings.py — 配置加载
- `TTSConfig` 类：从 `config/config.yaml` 加载，支持新旧配置结构兼容
- 自动设置 `HF_HUB_CACHE` 环境变量并创建目录
- 属性：`repo_id`, `device`, `local_config_path`, `local_model_path`, `default_voices`, `available_voices`

### schemas.py — 数据模型
- `TTSRequest`：请求校验 (text, lang, voice, speed, format)
- `VoiceInfo`, `VoicesResponse`, `HealthResponse`：响应模型

### service.py — 服务编排
- `init_service()`：从 config 注册引擎
- `startup()`：加载默认引擎
- `shutdown()`：卸载所有引擎

### engines/base.py — 抽象接口
```python
class BaseTTSEngine(ABC):
    @abstractmethod
    def load(self) -> None: ...
    @abstractmethod
    def unload(self) -> None: ...
    @abstractmethod
    def synthesize(self, text, lang_code, voice, speed) -> Generator[SynthesisResult]: ...
    def synthesize_single(self, ...) -> np.ndarray: ...  # 有默认实现
    @abstractmethod
    def get_voices(self) -> Dict[str, List[str]]: ...
    @abstractmethod
    def get_languages(self) -> List[str]: ...
    @abstractmethod
    def get_meta(self) -> EngineMeta: ...
    @abstractmethod
    def get_status(self) -> dict: ...
    def audio_to_wav_bytes(self, audio, sample_rate) -> bytes: ...  # 工具方法
```

### engines/kokoro.py — Kokoro 适配器
- `KokoroEngine(BaseTTSEngine)`：封装 `kokoro.KModel` + `kokoro.KPipeline`
- 模型共享：一个 KModel 被所有语种 pipeline 复用
- 缓存拦截：`synthesize_single()` 先查 Redis，命中直接返回，未命中则 GPU 合成后写入缓存
- 模型摘要：`load()` 时计算 `_model_digest`（前 64KB SHA256 + 文件大小），模型更新后缓存自动失效
- 离线音色加载：`_patch_voice_loading()` 拦截 `hf_hub_download`，优先读本地文件
- 设备管理：`_resolve_device()` 支持 cuda/cpu/auto

### engines/registry.py — 引擎注册表
- `EngineRegistry`：`register(name, engine)` / `get(name)` / `get_default()`
- 全局 `registry` 实例

### cache/redis_cache.py — Redis 缓存
- `RedisCache(BaseCache)`：封装合成结果缓存
- 键 = `tts:cache:{model_digest}:{text_hash}`，TTL 24h，命中时续期
- 模型摘要变化 → 键自动隔离，旧缓存自然过期

### utils/logging.py — 日志系统
- `ConsoleFormatter`：彩色终端 (stderr)，human-readable
- `JsonFormatter`：JSON 格式 (stdout / 文件)
- `TimedRotatingFileHandler`：每日轮转，保留 30 天
- `RequestIDFilter`：从 `contextvars` 自动注入 `req_id` 到所有日志

## 数据流

```
POST /tts {"text":"Hello","lang":"a"}
  │ Middleware: set_request_id(req_id) → contextvars
  ├─ engine.synthesize_single(text, lang, voice, speed)
  │   ├─ [Cache] Redis GET → HIT? → return cached audio (1ms)
  │   ├─ [Cache] MISS →
  │   │   engine.synthesize(text, lang, voice, speed)
  │   │   → pipeline(text, voice, speed, split_pattern)
  │   │   → G2P → phonemes → KModel.forward(...)
  │   │   → yield SynthesisResult(audio_np)
  │   ├─ np.concatenate(all_chunks)
  │   └─ [Cache] Redis SET (WAV bytes, 24h TTL)
  ├─ audio_to_wav_bytes → WAV
  └─ Response(content=wav_bytes, media_type="audio/wav")
```

## 设计决策

### ADR-1: src-layout
- **决策**：采用 `src/tts_service/` 目录结构
- **理由**：PyPA 推荐；避免意外导入当前目录代码；明确区分源码与配置/脚本/测试

### ADR-2: 抽象引擎接口
- **决策**：定义 `BaseTTSEngine` ABC，Kokoro 作为适配器实现
- **理由**：支持未来接入其他引擎（Coqui, XTTS 等）；统一 API 层代码，减少重复

### ADR-3: 离线优先
- **决策**：模型和音色优先从本地文件加载，`hf_hub_download` 作为 fallback
- **理由**：目标服务器可能无外网；模型文件预置在 `$HF_HUB_CACHE/` 本地目录

### ADR-4: 单 KModel 多 Pipeline
- **决策**：所有语种共享一个 KModel 实例，每个语种独立 KPipeline
- **理由**：KModel 是语言无关的，共享避免重复 GPU 显存占用

### ADR-5: 测试分层
- **决策**：`tests/unit/` (mock, <100ms) / `tests/integration/` (TestClient, mock engine) / `tests/smoke/` (真实 GPU)
- **理由**：CI 快速反馈 → 完整验证 → 端到端确认，三层递进

### ADR-6: 文件命名规范
- `server.py` (非 `main.py`) — 语义明确
- `schemas.py` (非 `models.py`) — Pydantic 推荐，避免与 ML model 混淆
- `settings.py` (非 `config.py`) — FastAPI 社区惯例

### ADR-7: Redis 缓存 + 模型摘要自动失效
- **决策**：合成结果缓存到 Redis，键包含模型文件摘要（前 64KB SHA256 + 文件大小）
- **理由**：模型更新后摘要变化 → 旧缓存自动冷寂 → 24h TTL 自动清理；不需要手动 flush

### ADR-8: Request-ID 全链路注入
- **决策**：通过 `contextvars` 在中间件设置 `req_id`，`logging.Filter` 自动注入到每条日志
- **理由**：HTTP 请求可贯穿 `kokoro.py`、`redis_cache.py` 等非 Web 层日志；无需手动传参
