# 部署指南

> 目标环境：Linux + NVIDIA GPU + conda

## 1. 环境要求

| 组件 | 版本/说明 |
|------|-----------|
| OS | Ubuntu 20.04+ / Rocky Linux 8+ |
| Python | 3.10 - 3.13 |
| CUDA | 11.8+ (推荐 12.1) |
| GPU 显存 | ≥ 4 GB (Kokoro-82M 约占用 1.5 GB) |
| conda | Miniconda / Anaconda |

### 系统级依赖

```bash
# espeak-ng — 非英语语种音素转换 (必需)
sudo apt-get install -y espeak-ng

# MeCab + unidic — 日语 G2P (日语合成必需)
# 见下方"日语额外依赖"章节
```

## 2. 创建虚拟环境

```bash
conda create -n myenv1 python=3.11 -y
conda activate myenv1
```

## 3. 安装 Python 依赖

```bash
cd $PROJECT_ROOT
pip install kokoro 'misaki[en]' fastapi uvicorn pyyaml soundfile numpy

# 中文支持
pip install 'misaki[zh]'

# 日语支持
pip install 'misaki[ja]'

# 缓存 (可选)
pip install redis
```

## 4. 准备模型文件

### 4.1 下载（在有网络的机器上执行）

### 4.2 拷贝到目标服务器

### 4.3 日语额外依赖 (unidic 词典)

```bash
# 在有网络的机器上下载
wget https://cotonoha-dic.s3-ap-northeast-1.amazonaws.com/unidic-3.1.0.zip

# 拷贝到服务器
scp unidic-3.1.0.zip user@your-server:$HF_HUB_CACHE/

# 在服务器上解压
DICDIR=$(python -c "import unidic; print(unidic.DICDIR)")
mkdir -p "$DICDIR"
unzip $HF_HUB_CACHE/unidic-3.1.0.zip -d "$DICDIR"
mv "$DICDIR/unidic/"* "$DICDIR/"
rmdir "$DICDIR/unidic"
touch "$DICDIR/mecabrc"
```

### 4.4 验证模型文件

```bash
ls $HF_HUB_CACHE/hexgrad/Kokoro-82M/config.json
ls $HF_HUB_CACHE/hexgrad/Kokoro-82M/kokoro-v1_0.pth
ls $HF_HUB_CACHE/hexgrad/Kokoro-82M/voices/af_heart.pt
```

## 5. 配置文件

编辑 `config/config.yaml`：

```yaml
hf_hub_cache: "$HF_HUB_CACHE"

engines:
  default: kokoro
  kokoro:
    type: kokoro
    repo_id: "hexgrad/Kokoro-82M"
    device: "cuda"                         # cuda | cpu | 空(自动)
    local_config_path: "$HF_HUB_CACHE/hexgrad/Kokoro-82M/config.json"
    local_model_path: "$HF_HUB_CACHE/hexgrad/Kokoro-82M/kokoro-v1_0.pth"

service:
  host: "0.0.0.0"
  port: 8765
  max_text_length: 5000
  enable_streaming: true

# --- Cache (optional: needs Redis) ---
cache:
  backend: "redis"                 # redis | none
  ttl: 86400                       # 24h TTL
  redis:
    host: "127.0.0.1"
    port: 6379
    db: 0

# --- Logging ---
logging:
  level: "INFO"
  format: "console"                # console | json
  file:
    enabled: true
    dir: "$HOME/logs/tts-service"
    rotation: "midnight"
    backup_count: 30

# --- Voices ---
default_voices:
  a: "af_heart"     # 美式英语
  b: "bf_emma"      # 英式英语
  z: "zf_xiaoxiao"  # 中文普通话
  j: "jf_alpha"     # 日语
  # ... 完整列表见 config.yaml
```

### 配置字段说明

| 字段 | 说明 |
|------|------|
| `hf_hub_cache` | HuggingFace 缓存目录，存放模型和音色 |
| `HF_HUB_OFFLINE` | 环境变量，设为 `1` 强制离线模式（跳过网络 HEAD 探测）。当 `local_*_path` 已配时自动设置 |
| `engines.default` | 默认引擎名称 |
| `engines.kokoro.device` | `cuda`(GPU) / `cpu` / `""`(自动检测) |
| `engines.kokoro.local_*_path` | 离线模式：指定本地 config.json 和 .pth 路径。留空则从 HF 下载 |
| `service.host/port` | 监听地址 |
| `service.enable_streaming` | 是否开启流式端点 |
| `default_voices` | 各语种默认音色 |
| `available_voices` | 各语种可用音色列表 |
| `cache.backend` | `redis` / `none`。Redis 缓存合成结果，同文本同参数命中 <5ms |
| `cache.ttl` | 缓存过期秒数 (默认 86400 = 24h) |
| `cache.redis.host/port` | Redis 服务器地址 |
| `logging.level` | `DEBUG` / `INFO` / `WARNING` / `ERROR` |
| `logging.format` | `console` (彩色终端) / `json` (结构化) |
| `logging.file.enabled` | 是否开启日志文件轮转 |
| `logging.file.dir` | 日志目录，每日轮转，保留 30 天 |

## 6. 启动服务

**注意**: 项目使用 src-layout，启动时必须设置 `PYTHONPATH=src`。

```bash
cd $PROJECT_ROOT

# 基础启动
PYTHONPATH=src TTS_ENGINE=kokoro TTS_LANGUAGES=a,b,z,j \
  CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE=$HF_HUB_CACHE HF_HUB_OFFLINE=1 \
  python -m uvicorn tts_service.server:app \
  --host 0.0.0.0 --port 8765 --workers 1
```

**环境变量说明**：

| 变量 | 说明 | 示例 |
|------|------|------|
| `TTS_ENGINE` | 引擎名称 | `kokoro` |
| `TTS_LANGUAGES` | 激活语种 (逗号分隔) | `a,b,z,j` |
| `CUDA_VISIBLE_DEVICES` | GPU 卡号 | `0` / `1` |
| `TTS_DEVICE` | 覆盖设备: `cpu` | `cpu` |
| `HF_HUB_CACHE` | 模型缓存目录 | `$HOME/data/tts_models` |
| `HF_HUB_OFFLINE` | 离线模式 | `1` |

### 方式一：直接启动 (uvicorn)


## 7. 验证部署

### 健康检查

```bash
curl http://localhost:8765/health
# {"status":"ok","device":"cuda","model_loaded":true,"available_languages":["a","b","j","z"]}
```

### 合成测试

```bash
curl -X POST http://localhost:8765/tts \
  -H "Content-Type: application/json" \
  -d '{"text":"Hello world","lang":"a"}' \
  -o hello.wav

aplay hello.wav
```

### 引擎列表

```bash
curl http://localhost:8765/engines
# {"active":"kokoro","engines":[{"name":"kokoro","version":"0.9.4",...}]}
```

## 8. Docker 部署

```bash
# 构建
docker build -t tts-service -f docker/Dockerfile .

# 运行 (模型目录挂载)
docker run -d \
  --gpus all \
  -p 8765:8765 \
  -v $HF_HUB_CACHE:/data/tts_models \
  -e HF_HUB_CACHE=/data/tts_models \
  --name tts-service \
  tts-service
```

## 常见问题

| 问题 | 解决 |
|------|------|
| `CUDA out of memory` | 减小并发数，或设置 `device: cpu` |
| `espeak-ng: command not found` | `sudo apt-get install espeak-ng` |
| `No such file: mecabrc` | 安装 unidic 词典 (见 4.3) |
| `Network is unreachable` | 确保 `local_config_path`/`local_model_path` 已配置 |
| `No default voice for language 'x'` | 检查 `default_voices` 配置 |
| 服务启动慢 | 首次加载模型约 5-6s (GPU)，后续复用缓存 |
