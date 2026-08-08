# SenseVoice Wyoming STT

這是一個把 [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) 串流 ONNX 語音辨識包裝成 [Wyoming Protocol](https://github.com/rhasspy/wyoming) 服務的 CPU-only bridge，可供 Home Assistant Assist 作為本機語音轉文字（STT）引擎。預設語言為粵語，輸入格式為 16 kHz、16-bit little-endian、單聲道 PCM。

## 快速開始：MacBook Docker Desktop

先啟動 Docker Desktop，然後在 Terminal 執行：

```bash
docker pull ghcr.io/benliu104/sensevoice-wyoming:latest

docker run -d \
  --name sensevoice-wyoming \
  --restart unless-stopped \
  -p 10300:10300 \
  -e SENSEVOICE_LANG=yue \
  ghcr.io/benliu104/sensevoice-wyoming:latest
```

查看狀態與日誌：

```bash
docker ps --filter name=sensevoice-wyoming
docker logs -f sensevoice-wyoming
```

停止及移除：

```bash
docker stop sensevoice-wyoming
docker rm sensevoice-wyoming
```

> 第一次啟動會預載映像內的 ONNX 模型，服務可用前可能需要一段時間；模型已在建置時下載並以 `models.sha256` 驗證，不會在正常容器啟動時重新下載。

## Docker Compose

專案內的 `docker-compose.yml` 使用相同映像、port、語言與健康檢查：

```bash
cd /path/to/sensevoice-wyoming
docker compose pull
docker compose up -d
docker compose ps
docker compose logs -f sensevoice-wyoming
```

健康檢查只使用 Python 標準函式庫的 `socket`，不依賴映像內沒有安裝的 `curl` 或 `nc`。

## 加入 Home Assistant

1. 開啟 Home Assistant。
2. 前往 **Settings > Devices & services**。
3. 選擇 **Add Integration**。
4. 搜尋並選擇 **Wyoming Protocol**。
5. 輸入：
   - **Host**：依部署拓撲選擇，見下表。
   - **Port**：`10300`
6. 完成後，把新增的 SenseVoice STT provider 指派給 Assist pipeline。

粵語使用者可以讓 Assist pipeline 繼續使用 `zh`（方便 conversation agent／intent
處理中文），同時讓容器保持預設 `SENSEVOICE_LANG=yue` 與
`SENSEVOICE_LANGUAGE_MODE=force`。服務會在 metadata 宣告 `yue` 與 `zh`
供 pipeline 選擇，但實際 SenseVoice 解碼固定使用粵語 token。

| 部署拓撲 | Home Assistant 內應填的 Host |
|---|---|
| Home Assistant 與 bridge 是分開的 Docker 容器，而且沒有加入同一個 user-defined network | `host.docker.internal`（Docker Desktop / MacBook） |
| 兩個容器已加入同一個 user-defined network | Compose service/container DNS 名稱，例如 `sensevoice-wyoming` |
| Home Assistant 在另一台機器 | 執行 bridge 主機的 LAN IP，例如 `192.168.1.20` |

若日後在 Linux mini PC 上把 Home Assistant 放在容器內，`host.docker.internal` 不一定會自動存在。建議把兩個服務加入同一個 user-defined Docker network，再以 `sensevoice-wyoming:10300` 連線；或使用 Linux 主機的 LAN IP。

## 語言設定

以 `SENSEVOICE_LANG` 選擇辨識語言，並以 `SENSEVOICE_LANGUAGE_MODE`
決定 Wyoming request 能否覆寫它：

- `force`（預設）：固定使用 `SENSEVOICE_LANG`。粵語模式會同時在 Wyoming
  metadata 宣告 `yue` 與 `zh`，讓現有 Home Assistant `zh` pipeline 仍可選用；
  實際 SenseVoice 解碼 token 維持 `yue`，不會被 pipeline 靜默切成普通話。
- `request`：接受 Wyoming `Transcribe.language`（支援
  `auto/en/ja/ko/yue/zh`）；request 未提供或不支援時回到
  `SENSEVOICE_LANG`。

| `SENSEVOICE_LANG` 值 | 用途 |
|---|---|
| `yue` | 粵語／廣東話（預設） |
| `zh` | 普通話／中文 |
| `en` | 英文 |
| `auto` | 由 SenseVoice 自動判斷（效果依模型與音訊而異） |

Docker 範例：

```bash
docker run -d --name sensevoice-wyoming --restart unless-stopped \
  -p 10300:10300 \
  -e SENSEVOICE_LANG=zh \
  -e SENSEVOICE_LANGUAGE_MODE=force \
  ghcr.io/benliu104/sensevoice-wyoming:latest
```

也可以直接啟動 Python server 時使用 `--lang`，它會覆蓋環境變數：

```bash
python server.py --host 0.0.0.0 --port 10300 --lang yue --preload
```

## Home Assistant 外部 VAD 與短句

本服務宣告 `requires_external_vad=true`，由 Home Assistant 判斷語音開始／結束並在
`AudioStop` 前送完整的 16 kHz PCM utterance。服務會把該段音訊一次過交給 pin 定版本
的 SenseVoice ONNX ASR path，避免已被 HA 截短的「開燈」等短句再被第二層 start VAD
吞掉。這個設計不會憑空補字；沒有音訊或模型沒有辨識結果時仍會回傳空 transcript。

## 本機建置 fallback

如果 GHCR 映像尚未發佈、無法拉取，或想自行重建：

```bash
git clone https://github.com/BenLiu104/sensevoice-wyoming.git
cd sensevoice-wyoming
docker build -t ghcr.io/benliu104/sensevoice-wyoming:latest .
docker run -d \
  --name sensevoice-wyoming \
  --restart unless-stopped \
  -p 10300:10300 \
  -e SENSEVOICE_LANG=yue \
  ghcr.io/benliu104/sensevoice-wyoming:latest
```

建置需要網路連線，以取得 Python 套件及 ModelScope 模型；Dockerfile 會在 build 期間執行 `fetch_models.py`，再以 `sha256sum --check models.sha256` 驗證所有模型檔案。基底 `python:3.11-slim` 與 Python/ONNX runtime 套件均應支援 `linux/amd64` 與 `linux/arm64`。若需要同時產生兩種架構並推送 registry，可使用：

```bash
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  -t ghcr.io/benliu104/sensevoice-wyoming:latest \
  --push .
```

### 架構及效能注意事項

- 映像是 CPU-only；沒有 GPU 加速設定。
- Apple Silicon MacBook 會使用 `linux/arm64`；Intel MacBook 使用 `linux/amd64`。
- 多架構映像必須由發佈者以 `buildx --platform linux/amd64,linux/arm64 --push` 建立 manifest；單純在某一台主機執行 `docker build` 只會產生該主機架構的本機映像。
- ONNX runtime 在不同 CPU 架構的速度會不同；mini PC 的記憶體與 CPU 較慢時，預載及首段辨識延遲可能較高。
- `host.docker.internal` 是 Docker Desktop 的便利 DNS 名稱，不應假設一般 Linux Docker 一定提供。

## 驗證

### 只檢查 Wyoming metadata

在 bridge 已啟動後執行：

```bash
python3 -m venv /tmp/sensevoice-wyoming-client
/tmp/sensevoice-wyoming-client/bin/pip install wyoming==1.10.0
/tmp/sensevoice-wyoming-client/bin/python wyoming_test.py 127.0.0.1 10300
```

應看到 `INFO response`，其中包含 `SenseVoice`、`SenseVoiceSmall` 與支援語言。

### 以 16 kHz WAV 做完整轉錄

```bash
/tmp/sensevoice-wyoming-client/bin/pip install numpy==1.26.4 soundfile
/tmp/sensevoice-wyoming-client/bin/python wyoming_test.py \
  127.0.0.1 10300 /path/to/mono-16k.wav
```

WAV 必須是 16 kHz；測試 client 會把多聲道音訊 downmix 成單聲道，但不會 resample。

### 專案測試（不下載、不載入模型）

```bash
python3 -m venv /tmp/sensevoice-wyoming-test
/tmp/sensevoice-wyoming-test/bin/pip install \
  -r requirements-test.txt wyoming==1.10.0 numpy==1.26.4
/tmp/sensevoice-wyoming-test/bin/pytest -q
python3 -m py_compile server.py wyoming_test.py
```

測試會用 stub runtime 與 fake processor 驗證 describe/info metadata、partial/final 累積及最終 Wyoming transcript event，不會建構 ONNX model，也不會下載模型。

## 授權與第三方歸屬

本專案自行撰寫的 bridge、容器與文件以 Apache License 2.0 發佈，詳見 `LICENSE`。第三方程式碼與模型仍各自受其上游授權及使用條款約束。

容器安裝或包含的主要第三方元件各自受其上游條款約束：

- `nikoseven/sense-voice-streaming-asr`：Apache License 2.0。
- `FunAudioLLM/SenseVoice` 與相關模型來源：請以其 repository／模型頁當時公布的授權及使用條款為準；檢查時其程式碼 repository 公布 MIT License。
- `rhasspy/wyoming`、ONNX Runtime、ModelScope、NumPy、OpenCC 等：各自依其上游授權。

重新散布映像前，發佈者應保留 `LICENSE`、`NOTICE`，並履行所有第三方 notice、模型授權及 Apache-2.0 再散布義務；本段不是法律意見。
