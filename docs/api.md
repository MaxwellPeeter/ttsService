# API 参考

## 基础信息

| 项目 | 值 |
|------|-----|
| Base URL | `http://{host}:8765` |
| Content-Type | `application/json` (请求) / `audio/wav` (单次) / `text/event-stream` (SSE) |
| 请求头 | `X-Request-ID: <your-id>` (可选，自定义链路追踪 ID；不传则自动生成) |
| 响应头 | `X-Request-ID: <id>` (每个响应均返回) |
| 字符编码 | UTF-8 |

---

## 端点总览

| 方法 | 路径 | 功能 |
|------|------|------|
| GET | `/health` | 健康检查 |
| GET | `/engines` | 引擎列表 |
| GET | `/voices` | 音色列表 (默认引擎) |
| POST | `/tts` | 单次合成 → WAV |
| POST | `/tts/stream` | 流式合成 → PCM |
| POST | `/tts/sse` | SSE 流式合成 |

---

## GET /health

返回服务健康状态。

**响应示例**：

```json
{
  "status": "ok",
  "device": "cuda",
  "model_loaded": true,
  "available_languages": ["a","b","j","z"]
}
```

| 字段 | 说明 |
|------|------|
| `status` | `ok`(正常) / `degraded`(模型未加载) |
| `device` | `cuda` / `cpu` |
| `model_loaded` | 模型是否已加载 |
| `available_languages` | 当前引擎激活的语种代码列表 (受 `engines.kokoro.languages` 配置控制) |

---

## GET /engines

返回已注册的 TTS 引擎列表。当前返回默认引擎的元信息。

**响应示例**：

```json
{
  "active": "kokoro",
  "engines": [
    {
      "name": "kokoro",
      "version": "0.9.4",
      "description": "Kokoro-82M open-weight TTS model",
      "supported_languages": ["a","b","j","z"],
      "supported_formats": ["wav"]
    }
  ]
}
```

---

## GET /voices

返回默认引擎的可用音色列表。

**响应示例**：

```json
{
  "voices": [
    {"name": "af_heart", "lang": "a", "lang_name": "American English"},
    {"name": "zf_xiaoxiao", "lang": "z", "lang_name": "Mandarin Chinese"}
  ],
  "default_voices": {
    "a": "af_heart",
    "z": "zf_xiaoxiao"
  }
}
```

---

## POST /tts — 单次合成

返回完整 WAV 音频文件。

**请求体** (`application/json`)：

```json
{
  "text": "Hello world",
  "lang": "a",
  "voice": "af_heart",
  "speed": 1.0,
  "format": "wav"
}
```

| 字段 | 类型 | 必需 | 默认值 | 说明 |
|------|------|------|--------|------|
| `text` | string | ✅ | — | 要合成的文本 (1-5000 字符) |
| `lang` | string | — | `a` | 语种代码 |
| `voice` | string | — | 语种默认 | 音色名称 |
| `speed` | float | — | `1.0` | 语速 (0.5 - 2.0) |
| `stream` | bool | — | `false` | 是否流式返回（保留字段） |
| `format` | string | — | `wav` | 输出格式 (`wav`) |
| `engine` | string | — | 默认引擎 | 指定 TTS 引擎 (多引擎部署时使用) |

**响应**：

- Status: `200 OK`
- Content-Type: `audio/wav`
- Headers:
  - `X-Audio-Duration`: 音频时长 (秒)
  - `X-Synthesis-Time`: 合成耗时 (秒)
  - `X-RTF`: 实时率 (越小越快)

**curl 示例**：

```bash
curl -X POST http://localhost:8765/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello world","lang":"a"}' \
  -o output.wav
```

**错误码**：

| 状态码 | 说明 |
|--------|------|
| 400 | 参数无效 (语种/音色不存在、语音越界) |
| 422 | 请求格式错误 (空文本、字段类型错误) |
| 500 | 合成失败 (模型错误) |

---

## POST /tts/stream — 流式合成

返回原始 PCM 音频流。

**请求体**：同 `POST /tts`

**响应**：

- Status: `200 OK`
- Content-Type: `audio/wav`
- Headers:
  - `X-Audio-Sample-Rate`: `24000`
  - `X-Audio-Channels`: `1`
  - `X-Audio-Bits`: `16`

**curl 示例**：

```bash
curl -X POST http://localhost:8765/tts/stream \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello world","lang":"a"}' \
  -o stream.raw
```

> 客户端应边接收边播放；若不支持流式播放，等待完整下载后播放。

---

## POST /tts/sse — SSE 流式合成

Server-Sent Events 格式，每个事件包含 base64 编码的 WAV chunk 和元数据。

**请求体**：同 `POST /tts`

**响应**：

- Content-Type: `text/event-stream`
- Headers: `Cache-Control: no-cache`, `Connection: keep-alive`

**事件格式**：

```
data: {"graphemes":"Hello","phonemes":"həlˈO","duration":0.520,"audio_b64":"UklGRiIA..."}

data: [DONE]
```

| 字段 | 说明 |
|------|------|
| `graphemes` | 输入文本片段 |
| `phonemes` | 音素表示 |
| `duration` | 片段时长 (秒) |
| `audio_b64` | base64 编码的 WAV 数据 |

**JavaScript 示例**：

```javascript
const resp = await fetch("http://localhost:8765/tts/sse", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ text: "Hello world" }),
});

const reader = resp.body.getReader();
const decoder = new TextDecoder();
while (true) {
  const { done, value } = await reader.read();
  if (done) break;
  const line = decoder.decode(value);
  if (line.startsWith("data: ") && !line.includes("[DONE]")) {
    const { audio_b64 } = JSON.parse(line.slice(6));
    const wav = atob(audio_b64);
    // Play wav...
  }
}
```

---

## 语种代码

| 代码 | 语言 | G2P 依赖 |
|------|------|----------|
| `a` | 美式英语 | misaki[en] |
| `b` | 英式英语 | misaki[en] |
| `e` | 西班牙语 | espeak-ng |
| `f` | 法语 | espeak-ng |
| `h` | 印地语 | espeak-ng |
| `i` | 意大利语 | espeak-ng |
| `j` | 日语 | misaki[ja] + unidic |
| `p` | 巴西葡萄牙语 | espeak-ng |
| `z` | 中文普通话 | misaki[zh] |

## 完整音色列表

见 `config/config.yaml` → `available_voices`，或调用 `GET /voices`。

默认音色：

| 语种 | 默认音色 |
|------|----------|
| a (美式英语) | af_heart |
| b (英式英语) | bf_emma |
| z (中文) | zf_xiaoxiao |
| j (日语) | jf_alpha |
