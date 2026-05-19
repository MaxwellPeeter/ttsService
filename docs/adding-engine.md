# 引擎接入指南

如何为 TTS Service 接入新的 TTS 引擎。

## 1. 理解接口

所有引擎必须实现 `BaseTTSEngine`（见 [架构设计 § engines/base.py](architecture.md)）：

```python
from tts_service.engines.base import BaseTTSEngine, SynthesisResult, EngineMeta

class BaseTTSEngine(ABC):
    @abstractmethod
    def load(self) -> None: ...
    @abstractmethod
    def unload(self) -> None: ...
    @abstractmethod
    def synthesize(self, text, lang_code, voice, speed) -> Generator[SynthesisResult]: ...
    # synthesize_single 有默认实现（收集所有 chunk 并 concatenate）
    @abstractmethod
    def get_voices(self) -> Dict[str, List[str]]: ...
    @abstractmethod
    def get_languages(self) -> List[str]: ...
    @abstractmethod
    def get_meta(self) -> EngineMeta: ...
    @abstractmethod
    def get_status(self) -> dict: ...
    def audio_to_wav_bytes(self, audio, sample_rate=24000) -> bytes: ...  # 工具方法
```

## 2. 最小实现模板

```python
# src/tts_service/engines/my_engine.py

import time
import numpy as np
from typing import Generator, Dict, List, Optional
from .base import BaseTTSEngine, SynthesisResult, EngineMeta

SAMPLE_RATE = 24000

class MyEngine(BaseTTSEngine):
    def __init__(self):
        self._model = None
        self._loaded = False

    def load(self) -> None:
        if self._loaded:
            return
        # 加载模型到内存/GPU
        # self._model = YourTTSModel.from_pretrained(...)
        self._loaded = True

    def unload(self) -> None:
        self._model = None
        self._loaded = False

    def synthesize(
        self,
        text: str,
        lang_code: str,
        voice: Optional[str] = None,
        speed: float = 1.0,
    ) -> Generator[SynthesisResult, None, None]:
        if not self._loaded:
            self.load()

        # 1. 文本预处理 (G2P / tokenization)
        # 2. 模型推理
        # 3. 分块输出

        audio = self._model.generate(text, voice=voice, speed=speed)

        yield SynthesisResult(
            graphemes=text,
            phonemes="",   # 引擎特有格式
            audio=audio.astype(np.float32),
            sample_rate=SAMPLE_RATE,
        )

    def get_voices(self) -> Dict[str, List[str]]:
        return {"en": ["voice1", "voice2"]}

    def get_languages(self) -> List[str]:
        return ["en"]

    def get_meta(self) -> EngineMeta:
        return EngineMeta(
            name="my_engine",
            version="1.0.0",
            description="My custom TTS engine",
            supported_languages=["en"],
            supported_formats=["wav"],
        )

    def get_status(self) -> dict:
        return {
            "device": "cpu",
            "model_loaded": self._loaded,
            "sample_rate": SAMPLE_RATE,
        }
```

## 3. 注册引擎

### 方式一：配置驱动（推荐）

编辑 `config/config.yaml`：

```yaml
engines:
  default: kokoro
  my_engine:
    type: my_engine
    model_path: "/path/to/model"
    device: "cuda"
```

在 `service.py` 的 `init_service()` 中添加：

```python
from .engines.my_engine import MyEngine

def init_service() -> None:
    # 注册 Kokoro
    registry.register("kokoro", KokoroEngine())

    # 注册自定义引擎
    my_engine = MyEngine()
    registry.register("my_engine", my_engine)
```

### 方式二：动态注册（无需改代码）

```python
from tts_service.engines.registry import registry
from tts_service.engines.my_engine import MyEngine

engine = MyEngine()
engine.load()
registry.register("my_engine", engine)
registry.default_name = "my_engine"  # 设为默认
```

## 4. 配置引擎参数

在 `config/config.yaml` 中为你的引擎添加配置段：

```yaml
engines:
  my_engine:
    type: my_engine
    model_path: "$HOME/data/my_tts_model"
    device: "cuda"
    default_voices:
      en: "voice1"
    available_voices:
      en: ["voice1", "voice2", "voice3"]
```

在引擎的 `__init__` 中读取：

```python
from ..settings import config

class MyEngine(BaseTTSEngine):
    def __init__(self):
        cfg = config.engine_config("my_engine")  # 读取 engines.my_engine 段
        self._model_path = cfg.get("model_path", "")
        self._device = cfg.get("device", "cpu")
```

## 5. 编写测试

### 单元测试 (`tests/unit/test_my_engine.py`)

```python
class TestMyEngine:
    def test_load_unload(self, mock_my_engine):
        engine = MyEngine()
        assert not engine._loaded
        engine.load()
        assert engine._loaded
        engine.unload()
        assert not engine._loaded

    def test_synthesize_yields_result(self, mock_my_engine):
        engine = MyEngine()
        engine.load()
        results = list(engine.synthesize("Hello", "en"))
        assert len(results) > 0
        assert isinstance(results[0], SynthesisResult)
        assert results[0].audio.dtype == np.float32

    def test_get_meta(self):
        engine = MyEngine()
        meta = engine.get_meta()
        assert meta.name == "my_engine"
        assert "en" in meta.supported_languages
```

### 集成测试 (`tests/integration/test_my_engine_api.py`)

```python
def test_api_with_custom_engine(client, mock_registry):
    # 注册自定义引擎并设为默认
    registry.register("my_engine", MyEngine())
    registry.default_name = "my_engine"

    response = client.post("/tts", json={"text": "Hello", "lang": "en"})
    assert response.status_code == 200
```

### 冒烟测试 (`tests/smoke/test_my_engine_real.py`)

```python
@pytest.mark.smoke
def test_real_synthesis():
    engine = MyEngine()
    engine.load()
    audio = engine.synthesize_single("Hello world", "en")
    assert len(audio) > 0
    wav = engine.audio_to_wav_bytes(audio)
    assert wav[:4] == b"RIFF"
```

## 6. 注意事项

- `synthesize_single()` 有默认实现（收集所有 chunk 并 concatenate），无需重写
- `audio_to_wav_bytes()` 已由基类提供（float32 → WAV int16），重采样需自行处理
- 语种代码建议遵循 BCP-47 或沿用项目惯例
- 如需流式输出，确保 `synthesize()` 按语义段落分 chunk，而非整段一次返回
- 离线环境：参考 `KokoroEngine._patch_voice_loading()` 模式
