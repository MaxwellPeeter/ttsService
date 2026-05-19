# 运维手册

## 日常操作

### 启动

```bash
conda activate myenv1
cd /home/machenglong/experiments/ttsService
PYTHONPATH=src TTS_ENGINE=kokoro TTS_LANGUAGES=a,b,z,j \
  CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE=/home/machenglong/data/tts_models HF_HUB_OFFLINE=1 \
  python -m uvicorn tts_service.server:app --host 0.0.0.0 --port 8765
```

### 停止

```bash
# Ctrl+C 或
kill $(lsof -t -i:8765)
```

### 重启

```bash
kill $(lsof -t -i:8765)
sleep 2
# 重新执行启动命令

### 查看状态

```bash
curl -s http://localhost:8765/health | python -m json.tool
```

### 查看引擎

```bash
curl -s http://localhost:8765/engines | python -m json.tool
```

---

## 日志

服务日志输出到 stdout，包含以下标记：

| 标记 | 来源 | 示例 |
|------|------|------|
| `[Server]` | FastAPI 启动/关闭 | `[Server] Starting TTS Service...` |
| `[KokoroEngine]` | 引擎操作 | `[KokoroEngine] Model loaded in 5.4s` |
| `[TTS]` | 合成请求 | `[TTS] lang=a voice=af_heart speed=1.0 text_len=11 audio_len=1.5s time=1.7s rtf=1.14x` |

### 关键日志事件

- `Model loaded in X.Xs` — 模型首次加载耗时
- `Loading voice from local: ...` — 音色从本地加载（正常）
- `Creating pipeline for lang_code=...` — 首次使用某语种
- `rtf=...` — 实时率，<1.0 为正常

---

## 健康监控

### /health 端点

```bash
watch -n 5 'curl -s http://localhost:8765/health | python -m json.tool'
```

| 告警条件 | 说明 |
|----------|------|
| `status: degraded` | 模型未加载，服务降级 |
| `model_loaded: false` | 模型加载失败，重启服务 |

### GPU 显存

```bash
watch -n 1 nvidia-smi
```

Kokoro-82M 正常占用约 1.5-2.0 GB。

### Redis 缓存

```bash
# 查看缓存命中/未命中
redis-cli -h 10.130.200.131 GET tts:stats:hits
redis-cli -h 10.130.200.131 GET tts:stats:misses

# 计算命中率
redis-cli -h 10.130.200.131 KEYS "tts:cache:*" | wc -l

# 查看某条缓存元信息
redis-cli -h 10.130.200.131 KEYS "tts:cache:*:meta"
```

**告警**: 命中率持续 < 50% → 缓存未生效；缓存键数持续增长 → TTL 未生效。

### Request-ID 追踪

每个 HTTP 请求自动注入 `X-Request-ID` (客户端传入优先，否则自动生成)。
日志文件的 JSON 记录中 `req_id` 字段可串联完整调用链。

```bash
# 查找某个请求的完整日志链
grep '"req_id":"a1b2c3d4"' ~/logs/tts-service/tts-service.log

# 输出:
# {"ts":"...","logger":"tts_service.server","msg":"POST /tts/sse status=200","req_id":"a1b2c3d4"}
# {"ts":"...","logger":"tts_service.kokoro","msg":"Cache MISS, digest=f4ddf44e918c","req_id":"a1b2c3d4"}
# {"ts":"...","logger":"tts_service.server","msg":"POST /tts/sse chunks=1 audio_len=3.0s","req_id":"a1b2c3d4"}
```

### 日志文件

```bash
# 查看今天日志 (JSON 格式)
cat ~/logs/tts-service/tts-service.log | jq .

# 实时追踪
tail -f ~/logs/tts-service/tts-service.log

# 历史日志 (保留 30 天)
ls ~/logs/tts-service/tts-service.log.*
```

## 性能基准

| 指标 | 正常范围 |
|------|----------|
| 模型加载 | 5-6s (首次) / 1-2s (缓存) |
| RTF (英语 <100字) | <1.0x |
| RTF (中文 <100字) | <2.0x |
| 并发 1 | 基准延迟 |
| 并发 5 | 延迟线性增长 |

---

## 常见故障排障

### 1. CUDA out of memory

**症状**：
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**解决**：
- 减少并发请求
- 在 `config/config.yaml` 设置 `device: cpu`
- 重启服务释放显存

### 2. espeak-ng not found

**症状**：
```
EspeakFallback not Enabled: OOD words will be skipped
```

**解决**：
```bash
sudo apt-get install -y espeak-ng
```

### 3. mecabrc missing (日语)

**症状**：
```
param.cpp(69) [ifs] no such file or directory: .../dicdir/mecabrc
```

**解决**：见 [部署指南 §4.3](deployment.md#43-日语额外依赖-unidic-词典)

### 4. 网络不可达

**症状**：
```
'[Errno 101] Network is unreachable'
```

**解决**：确保 `config.yaml` 中 `local_config_path` 和 `local_model_path` 已正确配置为本地文件路径。

### 5. 音色文件缺失

**症状**：
```
'[Errno 2] No such file or directory: .../voices/xxx.pt'
```

**解决**：确认音色文件已下载到 `HF_HUB_CACHE/hexgrad/Kokoro-82M/voices/`

### 6. 服务启动后无响应

```bash
# 检查端口
lsof -i:8765

# 检查日志
journalctl -u tts-service -f
```

---

## 模型更新

1. 下载新版模型文件到临时目录
2. 停止服务
3. 替换 `$HF_HUB_CACHE/hexgrad/Kokoro-82M/` 下对应文件
4. 更新 `config.yaml` 中路径（如有变化）
5. 启动服务，验证 `/health`

---

## 备份与恢复

### 备份

```bash
# 配置
cp config/config.yaml config/config.yaml.bak.$(date +%Y%m%d)

# 模型 (大文件，按需)
tar -czf tts_models_backup_$(date +%Y%m%d).tar.gz \
  $HF_HUB_CACHE/hexgrad/Kokoro-82M/config.json \
  $HF_HUB_CACHE/hexgrad/Kokoro-82M/kokoro-v1_0.pth
```

### 恢复

```bash
# 配置
cp config/config.yaml.bak.YYYYMMDD config/config.yaml

# 模型
tar -xzf tts_models_backup_YYYYMMDD.tar.gz -C /
```
