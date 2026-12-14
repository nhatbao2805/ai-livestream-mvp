# Master Implementation Plan — AI Real-time Livestream 2D Talking Head (Demo 0 Đồng: Google Colab Free T4 + MacBook)

> **Mục tiêu:** Xây dựng bản Demo Sơ Khảo (MVP) **0 đồng** kết hợp **(1) AI giọng đọc clone từ giọng thật tiếng Việt** (`VieNeu-TTS`) và **(2) Người thật ngồi livestream cử động khớp miệng real-time** (`MuseTalk 1.5` + `LiveTalking`) chạy GPU trên **Google Colab Free (T4 16GB)**, điều khiển và xem trực tiếp từ **MacBook**.
>
> **Tính tự chứa (Self-contained):** Tài liệu này tổng hợp 100% kiến trúc, chi phí, bản quyền thương mại, tên file, port, biến môi trường, API contract, lệnh cài đặt, checklist nghiệm thu và mẫu Handoff Prompt.
>
> **Sơ đồ Kiến trúc & Luồng hệ thống (tách riêng):** Xem đầy đủ hình ảnh tổng quan và 4 sơ đồ Mermaid chi tiết tại [FLOW_DIAGRAM.md](./FLOW_DIAGRAM.md).

---

## 1. Tổng Quan Dự Án & Quy Ước Đồng Nhất

### 1.1. Kiến trúc 2 máy (Tách biệt hoàn toàn khỏi dự án khác)
- **Thư mục dự án trên MacBook:** `/Users/macbookpro2020/ai-livestream-mvp` (sử dụng môi trường ảo `.venv` riêng, **tách biệt 100% và không ảnh hưởng tới `podscare`** hay bất kỳ workspace nào khác).
- **Vai trò của MacBook (Local):** Chỉ chạy Web Control UI (`web/`) + FastAPI Orchestrator nhẹ (`orchestrator/llm_responder.py`) gọi **Gemini API Free Tier**. Không cài PyTorch/CUDA nặng ở máy local.
- **Vai trò của Google Colab Free (Tesla T4 16GB):** Chạy toàn bộ AI inference (`VieNeu-TTS` trên CPU ONNX + `MuseTalk 1.5 FP16` & `LiveTalking` WebRTC trên GPU T4), lưu cache weights/avatar trên **Google Drive** và mở kết nối HTTPS miễn phí qua **Cloudflare Tunnel (`cloudflared`)**.

### 1.2. Quy trình 3 bước chạy local hàng ngày (sau khi hoàn tất setup lần đầu)
1. **Bật GPU trên Colab (~2 phút):** Mở `notebooks/colab_livestream_demo.ipynb` trên Google Colab Free (T4), chạy **Cell 1** (Mount Drive) → **Cell 6** (TTS `:8001`) → **Cell 7** (LiveTalking `:8010`) → **Cell 8** (`cloudflared`) để lấy 2 link HTTPS (`COLAB_LIVETALKING_URL` và `COLAB_TTS_URL`).
2. **Bật bộ điều khiển trên MacBook (~5 giây):**
   ```bash
   cd /Users/macbookpro2020/ai-livestream-mvp
   source .venv/bin/activate
   uvicorn orchestrator.llm_responder:app --host 127.0.0.1 --port 8080
   ```
3. **Livestream trên trình duyệt Chrome:** Mở `http://127.0.0.1:8080`, dán 2 link Tunnel → bấm **Kết nối WebRTC** → sử dụng **Mode 1 (Đọc kịch bản)** hoặc **Mode 2 (Nhập comment để Gemini tự trả lời bằng giọng & mặt thật của bạn)**.

### 1.3. Bảng quy ước đồng nhất toàn dự án (Single Source of Truth)
| Tham số | Giá trị chuẩn | Ghi chú |
| :--- | :--- | :--- |
| **Đường dẫn dự án (MacBook)** | `/Users/macbookpro2020/ai-livestream-mvp` | Đã khởi tạo Khâu 0 & đồng bộ GitHub Private |
| **GitHub Repository (Private)** | `https://github.com/nhatbao2805/ai-livestream-mvp` | Nhánh `main`, đã push sẵn khung Khâu 0 + `docs/` |
| **Avatar ID mặc định** | `host_vn_01` | Dùng thống nhất ở `preprocess_video.py`, `.env`, `LiveTalking` |
| **Voice ID mặc định** | `user_clone` | Tên giọng thật đã đăng ký trong `VieNeu-TTS` |
| **Port TTS Service (Colab)** | `8001` (`TTS_SERVER_URL=http://127.0.0.1:8001`) | Chạy `VieNeu-TTS` + endpoint bridge `POST /speak_vn` |
| **Port LiveTalking (Colab)** | `8010` (`LIVETALKING_URL=http://127.0.0.1:8010`) | Chạy `MuseTalk 1.5` + WebRTC (`/offer`, `/humanaudio`, `/interrupt_talk`) |
| **Port Web Control (MacBook)** | `8080` (`http://127.0.0.1:8080`) | Chạy `orchestrator/llm_responder.py` + phục vụ `web/` |
| **Audio chuẩn cho MuseTalk** | `16000 Hz`, Mono, PCM 16-bit WAV | Resample chính xác tỉ lệ 3:1 từ 48kHz của `VieNeu-TTS` |
| **Video chuẩn cho MuseTalk** | `25 FPS`, `<= 720p`, không âm thanh (`-an`) | Bắt buộc 25 FPS (`16000 / 25 = 640` mẫu/frame) |

---

## 2. Ma Trận Chi Phí & Lộ Trình Nâng Cấp

| Giai đoạn / Phương án | Hạ tầng chính | Chi phí ước tính | Ưu điểm | Hạn chế & Khi nào nên chuyển |
| :--- | :--- | :--- | :--- | :--- |
| **Tầng 0: Demo Sơ Khảo (Hiện tại)** | **Google Colab Free (T4 16GB)** + `cloudflared` + Gemini Free + MacBook Local | **0 đồng** | Không tốn phí, kiểm chứng trọn vẹn công nghệ clone giọng thật + khớp môi 25 FPS tiếng Việt. | Phiên Colab tự ngắt sau 2–4h; cần chạy lại Cell 1, 6, 7, 8 khi mở lại. Không dùng cho production thương mại. |
| **Tầng 1: Nâng cấp Nhàn (API Cloud)** | **Simli API** (2D real-time avatar) + `VieNeu-TTS` / ElevenLabs / Vbee | **Từ \$10/tháng** *(Simli)* + phí TTS nếu dùng API | Không phải tự quản lý GPU/Colab/WebRTC; độ trễ rất thấp; chỉ cần điền `SIMLI_API_KEY` & `SIMLI_FACE_ID` vào `.env`. | Phụ thuộc vendor ngoài, chi phí tăng theo số phút phát trực tiếp. |
| **Tầng 2: Tự chủ 100% (Production Self-host)** | **Vast.ai / RunPod (RTX 4090 24GB)** chạy nguyên repo qua `deploy/vastai_start.sh` | **~\$0.3/giờ** *(chỉ trả tiền khi bật live)* | Giữ nguyên 100% mã nguồn & dữ liệu sinh trắc học nội bộ, không sửa code, FPS cực mượt, không bị ngắt phiên. | Cần bật/tắt instance GPU theo lịch livestream (hoặc cấu hình auto-scale nếu chạy 24/7). |

---

## 3. Bảng Bản Quyền Thương Mại Hóa (License Compliance)

Toàn bộ stack mã nguồn mở được chọn cho dự án đều sử dụng các giấy phép thân thiện với thương mại (**MIT / Apache 2.0**):

| Thành phần | Kho nguồn / Model | Giấy phép (License) | Thương mại hóa? | Ghi chú tuân thủ |
| :--- | :--- | :--- | :---: | :--- |
| **VieNeu-TTS** (v3/v2 Open-source) | `pnnbao97/VieNeu-TTS` (`vieneu`) | **Apache 2.0** | **Có** | Bản mã nguồn mở dùng thương mại tự do *(lưu ý bản v4 Cloud API là dịch vụ thương mại riêng)*. |
| **MuseTalk 1.5** | `TMElyralab/MuseTalk` | **MIT** | **Có** | Mã nguồn và trọng số `musetalkV15` cho phép dùng thương mại. |
| **LiveTalking** | `lipku/LiveTalking` | **Apache 2.0** | **Có** | Khung streaming WebRTC/RTMP dùng thương mại tự do. |
| **Whisper-tiny** | `openai/whisper-tiny` | **MIT** | **Có** | Audio encoder cho MuseTalk. |
| **SD-VAE** | `stabilityai/sd-vae-ft-mse` | **MIT** | **Có** | VAE giải mã vùng mặt 256×256 cho MuseTalk. |
| **DWPose** | `IDEA-Research/DWPose` / `MMPose` | **Apache 2.0** | **Có** | Trích xuất điểm mốc khuôn mặt/tư thế. |
| **Face Parsing (BiSeNet)** | `face-parsing.PyTorch` | **MIT** | **Có** | Phân vùng mặt/môi cho bước blending của MuseTalk. |
| **Silero VAD** | `snakers4/silero-vad` | **MIT** | **Có** | Cắt khoảng lặng âm thanh ở Khâu 1. |

### Nghĩa vụ `THIRD_PARTY_LICENSES.txt`
- Cả **MIT** và **Apache 2.0** đều cho phép sử dụng, chỉnh sửa, đóng gói và kinh doanh miễn phí **không cần mở mã nguồn dự án của bạn**, với điều kiện **bắt buộc đính kèm tệp `THIRD_PARTY_LICENSES.txt`** chứa đầy đủ dòng bản quyền (`Copyright`), nội dung giấy phép gốc và tệp `NOTICE` (nếu thư viện Apache 2.0 có cung cấp) khi phân phối hoặc triển khai sản phẩm.

### 3 lưu ý bắt buộc khi chuyển từ Demo 0đ sang Thương mại thật
1. **Bỏ Google Colab Free & Cloudflare Quick Tunnel:** Điều khoản Google Colab Free không cho phép chạy dịch vụ production/livestream thương mại lâu dài. Khi chạy thật, chuyển sang **Vast.ai / RunPod / GCP / AWS** (dùng `deploy/vastai_start.sh`) kết hợp domain + TURN server riêng.
2. **Đồng thuận sinh trắc học & Pháp lý Deepfake:** Giọng nói và khuôn mặt là dữ liệu sinh trắc học nhạy cảm. Bắt buộc có **văn bản/video đồng thuận có xác minh** từ chính chủ, gắn nhãn minh bạch **"AI-generated"** (và cân nhắc metadata C2PA theo EU AI Act Điều 50 & quy định chống giả mạo deepfake tại Việt Nam), mã hóa file mẫu và hỗ trợ xóa vĩnh viễn khi người dùng yêu cầu.
3. **Rà soát gói phụ trợ & LLM Paid Tier:** Khi thương mại hóa, chuyển **Gemini API từ Free Tier sang Paid Tier** (để dữ liệu khách hàng không bị dùng huấn luyện mô hình); đồng thời lưu ý `espeak-ng` dùng giấy phép **GPLv3** (khi chạy dạng CLI/process tách biệt trên server SaaS thì không làm lây nhiễm mã nguồn web, nhưng nếu đóng gói phân phối binary offline cho khách hàng thì cần kiểm tra kỹ hoặc thay bằng bộ phonemizer MIT/Apache).

---

## 4. Kế Hoạch Chi Tiết 100% Từng Khâu & Từng File (Khâu 0 → Khâu 5)

---

### KHÂU 0 — Khởi Tạo Cấu Trúc Repo & Cấu Hình Chung (Trên MacBook)
> **Trạng thái hiện tại:** Đã khởi tạo sẵn tại `/Users/macbookpro2020/ai-livestream-mvp` và đã push lên **GitHub Private** (`https://github.com/nhatbao2805/ai-livestream-mvp`). Hội thoại triển khai mới chỉ cần kiểm tra nhanh Checklist Khâu 0 (`.venv`, `.env`, `GEMINI_API_KEY`) rồi bắt tay ngay vào **Khâu 1**.

#### 0.1. Cây thư mục hoàn chỉnh (`ai-livestream-mvp/`)
```text
ai-livestream-mvp/
├── .env.example                     # Biến môi trường mẫu (copy thành .env để dùng)
├── .gitignore                       # Bỏ qua .env, weights/, *.wav, *.mp4, outputs/, __pycache__
├── README.md                        # Hướng dẫn vận hành 3 bước trên MacBook + Colab
├── THIRD_PARTY_LICENSES.txt         # (Bổ sung khi thương mại) Bản quyền MIT/Apache 2.0
├── requirements-mac.txt             # Dependencies siêu nhẹ cho MacBook (không cài PyTorch/CUDA)
├── requirements-voice.txt           # Dependencies Khâu 1–2 (VieNeu-TTS, soe-vinorm, Silero VAD)
├── avatar/
│   ├── custom_tts_client.py         # Cầu nối 16kHz PCM giữa voice/tts_service.py <-> LiveTalking
│   └── requirements-avatar.txt      # Dependencies OpenMMLab + LiveTalking cho Colab T4
├── configs/
│   └── app_config.yaml              # Cấu hình tập trung Audio/Video/WebRTC/LLM Persona
├── data/
│   ├── voice_ref/
│   │   ├── README.md                # Hướng dẫn thu âm mẫu 6–8s + kịch bản đủ 6 thanh điệu
│   │   ├── raw_sample.m4a           # (User tự cung cấp) File thu âm thô
│   │   ├── ref_clean.wav            # (Output Khâu 1) File sạch 48kHz Mono -18 LUFS
│   │   └── ref_transcript.txt       # (User tự cung cấp) Transcript chính xác 100%
│   └── avatar_ref/
│       ├── README.md                # Hướng dẫn quay video ngồi livestream 30–60s
│       ├── raw_host.mp4             # (User tự cung cấp) Video gốc từ điện thoại
│       └── processed_host_25fps.mp4 # (Output Khâu 3) Video 25 FPS, 720p, không tiếng
├── scripts/
│   ├── preprocess_audio.py          # FFmpeg (-18 LUFS) + Silero VAD cắt giọng mẫu
│   └── preprocess_video.py          # FFmpeg (25 FPS, 720p) + gọi genavatar_musetalk.py
├── voice/
│   ├── text_norm.py                 # Chuẩn hóa tiếng Việt (soe-vinorm) + tách câu streaming
│   ├── tts_service.py               # FastAPI server (:8001): /health, /tts, /tts/stream, /speak_vn
│   └── test_voice.py                # Script test 10 câu tiếng Việt khó + đo RTF/TTFA
├── notebooks/
│   └── colab_livestream_demo.ipynb  # Notebook 8 Cell chạy 0đ trên Google Colab Free T4
├── orchestrator/
│   ├── __init__.py
│   └── llm_responder.py             # FastAPI trên MacBook (:8080): Gemini Free + Proxy Colab
├── web/
│   ├── index.html                   # Web Control UI (0-build, mở thẳng trình duyệt)
│   └── app.js                       # WebRTC client + Mode 1 (Kịch bản) + Mode 2 (Comment)
├── tests/
│   └── test_e2e_pipeline.py         # Pytest kiểm thử toàn bộ chuỗi tích hợp
└── deploy/
    └── vastai_start.sh              # Script 1 lệnh nâng cấp lên Vast.ai RTX 4090 (~$0.3/h)
```

#### 0.2. Đặc tả cấu hình lõi Khâu 0
1. **`.env.example`**
   ```env
   # === LLM (Google AI Studio - Free Tier) ===
   GEMINI_API_KEY=your_gemini_api_key_here
   GEMINI_MODEL=gemini-2.5-flash

   # === Kết nối sang Google Colab Free (cập nhật mỗi lần bật Colab) ===
   COLAB_LIVETALKING_URL=https://xxxx-lt.trycloudflare.com
   COLAB_TTS_URL=https://xxxx-tts.trycloudflare.com

   # === Cấu hình nội bộ trên Colab / Vast.ai ===
   TTS_SERVER_URL=http://127.0.0.1:8001
   LIVETALKING_URL=http://127.0.0.1:8010
   TTS_MODE=v3turbo
   TTS_DEVICE=cpu
   TTS_PRECISION=int8
   VOICE_REF_PATH=data/voice_ref/ref_clean.wav
   VOICE_NAME=user_clone
   AVATAR_ID=host_vn_01

   # === Web Control Server trên MacBook ===
   LOCAL_HOST=127.0.0.1
   LOCAL_PORT=8080

   # === (Tùy chọn) Nâng cấp thương mại nếu bỏ Colab/GPU ===
   SIMLI_API_KEY=
   SIMLI_FACE_ID=
   ```
2. **`configs/app_config.yaml`**: Chứa các khối `audio` (`musetalk_sr: 16000`, `tts_native_sr: 48000`, `target_lufs: -18.0`, `min_chunk_words: 8`, `max_chunk_words: 28`), `video` (`fps: 25`, `max_height: 720`, `avatar_id: "host_vn_01"`), `webrtc` (Google STUN + mục `turn_servers` dự phòng), và `llm` (`max_output_tokens: 120`, `temperature: 0.7`, `system_prompt` tính cách livestreamer tiếng Việt trả lời ngắn 1–3 câu, **cấm markdown `*`, `#`, emoji**).
3. **`requirements-mac.txt`**: `fastapi>=0.115.0`, `uvicorn[standard]>=0.30.0`, `httpx>=0.27.0`, `pyyaml>=6.0.2`, `python-dotenv>=1.0.1`, `google-genai>=1.0.0`, `pytest>=8.3.0`.

#### Checklist Nghiệm Thu Khâu 0
- [ ] Thư mục `/Users/macbookpro2020/ai-livestream-mvp` có đủ cấu trúc chuẩn và đã đồng bộ GitHub Private.
- [ ] Đã cài `.venv` riêng trên MacBook (`python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements-mac.txt`).
- [ ] Đã tạo `.env` từ `.env.example` và điền `GEMINI_API_KEY` (lấy miễn phí tại Google AI Studio).

---

### KHÂU 1 — Thu Âm & Tiền Xử Lý Giọng Thật (`data/voice_ref/` & `scripts/preprocess_audio.py`)

#### 1.1. Đặc tả từng file
1. **`data/voice_ref/README.md`**
   - Quy chuẩn thu âm: Micro rời hoặc iPhone/MacBook đặt cách miệng `15–20 cm`, lệch trục 30° (tránh âm bật hơi `p/b`), phòng đóng cửa tắt quạt/điều hòa. Thu 3 lần chọn 1 đoạn **6–8 giây** sạch nhất lưu thành `data/voice_ref/raw_sample.m4a` (hoặc `.wav`).
   - **Kịch bản đọc mẫu chuẩn đủ 6 thanh điệu tiếng Việt (ngang, huyền, sắc, hỏi, ngã, nặng — ~7–8 giây):**
     > *"Xin chào mọi người đang xem buổi phát trực tiếp hôm nay, mình sẽ chia sẻ những thông tin hữu ích và giải đáp ngay mọi thắc mắc của các bạn nhé."*
   - Tạo `data/voice_ref/ref_transcript.txt` chứa chính xác 100% câu đã đọc (UTF-8, chuẩn Unicode NFC).
2. **`scripts/preprocess_audio.py`**
   - **CLI:**
     ```bash
     python scripts/preprocess_audio.py \
       --input data/voice_ref/raw_sample.m4a \
       --output data/voice_ref/ref_clean.wav \
       --sr 48000 \
       --target-lufs -18.0 \
       --max-sec 8.5
     ```
   - **Luồng xử lý bên trong:**
     1. Gọi `ffmpeg` lọc ù nền `< 80Hz`, ép Mono 16-bit PCM, chuẩn hóa âm lượng `-18 LUFS` (`highpass=f=80,loudnorm=I=-18:TP=-1.5:LRA=11`).
     2. Chạy **Silero VAD** (`silero_vad.load_silero_vad()`) trên bản 16kHz để lấy `speech_timestamps`, ánh xạ ngược về file 48kHz gốc để cắt sạch khoảng lặng thừa đầu/cuối (giữ dải tần 48kHz).
     3. Kiểm tra độ dài: báo lỗi nếu `< 3.0s`; cắt mềm tại điểm kết thúc speech gần nhất nếu `> 8.5s`.
     4. Xuất `data/voice_ref/ref_clean.wav` và in báo cáo JSON (`duration_sec`, `sample_rate`, `peak_dbfs`, `status: OK`).

#### Checklist Nghiệm Thu Khâu 1
- [ ] Có đủ `data/voice_ref/raw_sample.m4a` và `data/voice_ref/ref_transcript.txt` khớp 100%.
- [ ] Chạy `scripts/preprocess_audio.py` trả về `status: OK`, không lỗi.
- [ ] Nghe lại `data/voice_ref/ref_clean.wav`: dài `5–8.5s`, Mono 48kHz, âm lượng đều, không tiếng quạt/vang, không mất chữ đầu/cuối.

---

### KHÂU 2 — Module AI Giọng Đọc Tiếng Việt (`voice/` & `requirements-voice.txt`)

> **Kiến trúc đã kiểm chứng:** Package PyPI chính thức của `pnnbao97/VieNeu-TTS` là **`vieneu`**, chạy mặc định bằng **CPU ONNX Runtime (0 GB VRAM GPU)** đạt ~2× real-time ở 48 kHz (`v3turbo`), giúp giữ trọn 16 GB VRAM của Google Colab T4 cho `MuseTalk 1.5`.

#### 2.1. Dependencies (`requirements-voice.txt`)
- Cài system libs trước: `sudo apt-get install -y ffmpeg espeak-ng` (Colab/Ubuntu) hoặc `brew install ffmpeg espeak-ng` (MacBook).
```text
vieneu>=0.2.0
soe-vinorm>=0.1.0
silero-vad>=5.1.2
soundfile>=0.12.1
numpy>=1.24.0,<2.0.0
scipy>=1.11.0
fastapi>=0.115.0
uvicorn[standard]>=0.30.0
pydantic>=2.7.0
httpx>=0.27.0
```
*(Nếu chạy test local trên MacBook Apple Silicon: `pip install vieneu --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/metal/`).*

#### 2.2. Đặc tả từng file
1. **`voice/text_norm.py`**
   - `normalize_vi_text(text: str) -> str`: Chuẩn hóa Unicode NFC, lọc bỏ emoji/markdown/URL, đổi viết tắt livestream (`150k` → `150 nghìn`, `VNĐ` → `đồng`, `cmt` → `bình luận`, `sp` → `sản phẩm`, `freeship` → `miễn phí vận chuyển`), sau đó chạy `SoeNormalizer().normalize(text)` (fallback `vinorm` → regex nếu thiếu) để chuyển số, ngày tháng, đơn vị sang chữ tiếng Việt.
   - `split_for_streaming(text: str, min_words: int = 8, max_words: int = 28) -> list[str]`: Tách theo câu/mệnh đề, ưu tiên chunk đầu ngắn `8–15` từ để giảm tối đa **TTFA (Time To First Audio)**.
2. **`voice/tts_service.py`** (FastAPI `:8001`, chạy `--workers 1`)
   - Startup (`lifespan`): Khởi tạo `Vieneu(mode=TTS_MODE, backbone_device=TTS_DEVICE, precision=TTS_PRECISION)`, đăng ký `tts.add_voice(name="user_clone", audio_path=VOICE_REF_PATH)` 1 lần duy nhất + chạy 1 câu warmup.
   - Resampling nhanh: `scipy.signal.resample_poly(audio_48k, up=1, down=3)` chuyển từ 48kHz → **16kHz PCM 16-bit** (`< 2ms`, không cần subprocess FFmpeg).
   - **API Contract:**
     - `GET /health`: Trả `{status: "ok", engine: "vieneu", mode, device, voice_loaded: "user_clone", native_sr: 48000}`.
     - `POST /tts`: Nhận `{text, voice, sample_rate: 16000, normalize: true}` → trả `audio/wav` kèm headers `X-TTFA-Ms`, `X-Gen-Ms`, `X-RTF`.
     - `POST /tts/stream`: Trả `StreamingResponse(media_type="audio/pcm")` từng chunk 16kHz PCM 16-bit từ `tts.infer_stream()`.
     - `POST /speak_vn` *(Bridge Endpoint cho Khâu 3–4)*: Nhận `{text, sessionid, interrupt}` → tự gọi `normalize_vi_text` → sinh WAV 16kHz → gọi thẳng `avatar/custom_tts_client.py` đẩy sang `LiveTalking` `POST http://127.0.0.1:8010/humanaudio`.
3. **`voice/test_voice.py`**
   - Chạy tự động **10 câu tiếng Việt khó** (6 thanh điệu, số tiền `280.000 VNĐ`, ngày giờ `15/12/2026`, song ngữ Anh–Việt, câu hỏi livestream, đoạn dài 45 từ, và câu chứa nhiều âm bật môi `b/p/m/o/u`), lưu WAV vào `outputs/voice_tests/` và in bảng đo `RTF`, `TTFA_ms`.

#### Checklist Nghiệm Thu Khâu 2
- [ ] Unit test `voice/text_norm.py` chuẩn hóa đúng `"280.000 VNĐ ngày 15/12/2026 giảm 20%"` và cắt chunk `8–28` từ.
- [ ] `uvicorn voice.tts_service:app --host 0.0.0.0 --port 8001 --workers 1` chạy sạch; `GET /health` trả `200 OK`.
- [ ] `python voice/test_voice.py` đạt **10/10 PASS**, `RTF < 0.6` (CPU) hoặc `< 0.25` (GPU), `TTFA < 800ms`.
- [ ] Nghe 10 file WAV đầu ra: giống màu giọng thật, chuẩn 6 thanh điệu tiếng Việt, không méo tiếng hay mất chữ cuối.

---

### KHÂU 3 — Video Ngồi Livestream & Module Avatar Real-time trên Google Colab Free T4 (`avatar/`, `scripts/preprocess_video.py`, `notebooks/`)

#### 3.1. Đặc tả từng file
1. **`data/avatar_ref/README.md`**
   - Quay `raw_host.mp4` dài **30–60 giây** (không quá 60s để tránh tràn 12.7 GB System RAM của Colab Free), đặt điện thoại cố định trên tripod ngang tầm mắt, ánh sáng đều mặt, phông nền tĩnh.
   - **Quy tắc vàng cho MuseTalk:** **Giữ miệng khép tự nhiên (silent/closed mouth)** suốt video mẫu, chớp mắt và thở nhẹ tự nhiên, **không đưa tay che mặt**, không xoay đầu quá ±15°, giữ tư thế đầu ở giây 0 và giây cuối giống nhau để idle-loop mượt.
2. **`scripts/preprocess_video.py`**
   - **CLI:**
     ```bash
     python scripts/preprocess_video.py \
       --input data/avatar_ref/raw_host.mp4 \
       --output data/avatar_ref/processed_host_25fps.mp4 \
       --avatar_id host_vn_01 \
       --max_height 720 \
       --bbox_shift 0 \
       --livetalking_dir /content/LiveTalking \
       --run_genavatar
     ```
   - Chạy FFmpeg chuẩn hóa đúng **25 FPS**, scale `720p`, xóa track audio (`-an`), sau đó tự tìm và gọi `genavatar_musetalk.py` của `lipku/LiveTalking` để tạo thư mục cache `/content/LiveTalking/data/avatars/host_vn_01/` (`full_imgs/`, `coords.pkl`, `mask_coords_list.pkl`).
3. **`avatar/custom_tts_client.py`**
   - **Chế độ A — Zero-Patch Bridge (`AudioBridgeClient`, dùng mặc định cho MVP):** Không sửa mã nguồn gốc của `lipku/LiveTalking`. Nhận `text` + `sessionid` → gọi `POST http://127.0.0.1:8001/tts` (16kHz PCM WAV) → nếu `interrupt=True` gọi `POST http://127.0.0.1:8010/interrupt_talk` → đẩy file WAV sang `POST http://127.0.0.1:8010/humanaudio` (multipart `file` + `sessionid`).
   - **Chế độ B — Native `BaseTTS` Plugin (tùy chọn nâng cấp streaming):** Class kế thừa `BaseTTS` của `LiveTalking/ttsreal.py`, đọc stream từ `/tts/stream`, cắt đúng 640 mẫu (40ms @ 16kHz) đẩy vào `put_audio_frame()`.
4. **`avatar/requirements-avatar.txt`**: Bộ `openmim`, `mmengine`, `mmcv>=2.0.1`, `mmdet>=3.1.0`, `mmpose>=1.1.0` và các gói của `LiveTalking` (`aiortc`, `aiohttp`, `resampy`, `diffusers`, `transformers`, `accelerate`, `einops`).
5. **`notebooks/colab_livestream_demo.ipynb` (Đặc tả chi tiết 8 Cells):**
   - **Cell 1:** Kiểm tra `!nvidia-smi` (Tesla T4 15360 MiB) + Mount Google Drive (`/content/drive/MyDrive/ai-livestream-cache/`) lưu cache weights & avatar.
   - **Cell 2:** Clone repo `ai-livestream-mvp` và `https://github.com/lipku/LiveTalking.git` vào `/content/LiveTalking`, tạo symlink `models/` và `data/avatars/` trỏ vào Google Drive cache.
   - **Cell 3:** Cài system deps (`ffmpeg`, `espeak-ng`) + `openmim` (`mmengine`, `mmcv`, `mmdet`, `mmpose`) + `requirements-avatar.txt` + `requirements-voice.txt`.
   - **Cell 4:** Tải weights về Drive (chỉ tải nếu chưa có): `TMElyralab/MuseTalk` (`musetalkV15/musetalk.json`, `musetalkV15/unet.pth`, `dwpose`, `face-parse-bisent`), `stabilityai/sd-vae-ft-mse`, `openai/whisper-tiny`, và weights `VieNeu-TTS`.
   - **Cell 5:** Chạy `scripts/preprocess_video.py --run_genavatar` (chỉ chạy 1 lần ~2 phút; các lần mở lại Colab tự bỏ qua vì đã lưu trên Drive).
   - **Cell 6:** Khởi động nền `uvicorn voice.tts_service:app --host 0.0.0.0 --port 8001 --workers 1`, poll `GET http://127.0.0.1:8001/health` đến khi `200 OK`.
   - **Cell 7:** Khởi động nền `LiveTalking` với MuseTalk 1.5 FP16:
     ```bash
     python /content/LiveTalking/app.py \
       --transport webrtc \
       --model musetalk \
       --avatar_id host_vn_01 \
       --listenport 8010 \
       --max_session 2 \
       --stun "stun:stun.l.google.com:19302"
     ```
   - **Cell 8:** Tải binary `cloudflared-linux-amd64` (0 đồng), mở 2 tunnel public cho port `8010` (`COLAB_LIVETALKING_URL`) và port `8001` (`COLAB_TTS_URL`), in rõ 2 link `https://...trycloudflare.com` ra màn hình để copy vào `.env`/UI trên MacBook + vòng lặp keep-alive in VRAM/trạng thái mỗi 30 giây.

#### 3.2. Dự toán VRAM trên Google Colab Free T4 (16 GB VRAM)
| Thành phần | Chế độ chạy | VRAM ước tính |
| :--- | :--- | :---: |
| CUDA Context + PyTorch Runtime | Base | ~0.8 GB |
| MuseTalk 1.5 UNet + SD-VAE + Whisper-Tiny | **FP16** (`--use_float16`) | ~2.3 GB |
| Inference Activations & Batch Buffer | `batch_size=4..8` | ~1.5 – 2.2 GB |
| `VieNeu-TTS` (Khâu 2) | **CPU ONNX (`int8`)** | **0.0 GB** *(hoặc ~1.5 GB nếu bật GPU)* |
| `LiveTalking` WebRTC (`aiortc`) | CPU | 0.0 GB |
| **TỔNG PEAK VRAM** | **Chạy đồng thời 100%** | **~5.3 GB / 15.36 GB (An toàn, dư > 9 GB)** |

#### Checklist Nghiệm Thu Khâu 3
- [ ] `ffprobe` xác nhận `processed_host_25fps.mp4` đúng `25/1` FPS, `height <= 720`, không có audio stream; thư mục `data/avatars/host_vn_01/` có đủ `full_imgs/` và `coords.pkl`.
- [ ] Chạy đồng thời Cell 6 + 7 + 8 liên tục 5 phút: `nvidia-smi` giữ VRAM `< 10,000 MiB`, không OOM.
- [ ] Mở WebRTC từ Chrome trên MacBook thấy người thật ngồi idle-loop mượt (`>= 20–25 FPS`), không màn hình đen.
- [ ] Test câu âm bật môi (*"Bốn phương mười hướng, mua bún bò buổi sáng bốn mươi nghìn đồng"*): lệch tiếng–hình trong `±50ms`, môi khép rõ âm `b/p/m`, tròn môi `o/ô/u`, lệnh Interrupt dừng nói trong `< 500ms`.

---

### KHÂU 4 — Web Control UI & Orchestrator Chạy Nhẹ Trên MacBook (`orchestrator/` & `web/`)

#### 4.1. Đặc tả từng file
1. **`orchestrator/llm_responder.py`** (FastAPI `:8080` chạy trên MacBook)
   - Phục vụ giao diện `web/` và làm proxy sang Colab để **tránh 100% lỗi CORS**.
   - Dùng SDK chính thức `google-genai` (`gemini-2.5-flash` Free Tier) với retry backoff khi gặp `429` và regex lọc sạch markdown/emoji.
   - **Endpoints:**
     - `GET /`: Trả `web/index.html`.
     - `GET /api/status`: Ping `COLAB_TTS_URL/health` + `COLAB_LIVETALKING_URL`, trả trạng thái Online/Offline và RTT (ms).
     - `POST /api/config/tunnel`: Cập nhật nóng `COLAB_LIVETALKING_URL` & `COLAB_TTS_URL` từ UI mà không cần restart server.
     - `POST /api/webrtc/offer`: Proxy SDP offer từ trình duyệt → `POST {COLAB_LIVETALKING_URL}/offer` → trả `{sdp, type, sessionid}`.
     - `POST /api/speak` *(Mode 1 — Đọc kịch bản)*: Nhận `{sessionid, text, interrupt}` → gọi `POST {COLAB_TTS_URL}/speak_vn` → trả `{ok, latency_ms}`.
     - `POST /api/comment` *(Mode 2 — AI Livestreamer tự động)*: Nhận `{sessionid, viewer_name, comment, interrupt}` → gọi Gemini sinh câu trả lời tiếng Việt ngắn (1–3 câu) → gọi `POST {COLAB_TTS_URL}/speak_vn` → trả `{reply_text, llm_ms, total_ms}`.
     - `POST /api/interrupt`: Gọi `POST {COLAB_LIVETALKING_URL}/interrupt_talk` với `{"sessionid": ...}`.
2. **`web/index.html` & `web/app.js`** (HTML5 + Vanilla JS, 0 bước build)
   - **Top Bar:** Ô dán 2 link Colab Tunnel, nút Kết nối / Ngắt kết nối WebRTC, đèn báo trạng thái + đồng hồ đo **LLM ms / RTT ms / WebRTC FPS** (đọc từ `pc.getStats()`).
   - **Cột trái:** Khung `<video id="avatarVideo" autoplay playsinline>` phát livestream 2D Talking Head + nút **Dừng nói ngay (Interrupt)**.
   - **Cột phải:**
     - *Tab Mode 1 (Đọc kịch bản):* Nhập câu tiếng Việt + 3 nút câu mẫu nhanh (Chào khán giả, Giới thiệu, Cảm ơn).
     - *Tab Mode 2 (Mô phỏng Comment Livestream):* Nhập tên khán giả + comment → xem log hội thoại (Comment → Gemini trả lời → Avatar tự nói khớp môi).

#### Checklist Nghiệm Thu Khâu 4
- [ ] Chạy `uvicorn orchestrator.llm_responder:app --host 127.0.0.1 --port 8080` trên MacBook và mở `http://127.0.0.1:8080` thành công.
- [ ] Dán link Colab Tunnel → bấm Kết nối WebRTC → hiện hình livestream mượt trên trình duyệt.
- [ ] Test Mode 1 (gõ câu bất kỳ) và Mode 2 (gửi comment giả lập): Gemini trả lời tự nhiên, không ký tự lạ, Avatar đọc đúng giọng thật của bạn và nhép môi khớp trong `~2–3 giây`.

---

### KHÂU 5 — Kiểm Thử E2E, Xử Lý Sự Cố & Lộ Trình Nâng Cấp (`tests/` & `deploy/`)

#### 5.1. Đặc tả từng file
1. **`tests/test_e2e_pipeline.py`** (chạy `pytest tests/test_e2e_pipeline.py` trên MacBook):
   - `test_env_and_config`: Kiểm tra `.env` và `configs/app_config.yaml` hợp lệ.
   - `test_colab_tunnels_reachable`: Kiểm tra `GET /api/status` trả `200 OK` trong `< 2000ms`.
   - `test_gemini_livestream_reply`: Gửi comment mẫu tiếng Việt, kiểm tra câu trả lời có dấu, không markdown `*`/`#`, `< 60` từ, latency `< 3000ms`.
   - `test_tts_and_bridge_contract`: Kiểm tra `POST /tts` trả audio WAV 16kHz hợp lệ.
2. **`deploy/vastai_start.sh`** (Nâng cấp lên Vast.ai RTX 4090 ~\$0.3/giờ mà không sửa 1 dòng code):
   - Script 1 lệnh cài dependencies, tải weights nếu thiếu, chạy song song `voice/tts_service.py (:8001)` và `LiveTalking (:8010)`, mở `cloudflared` (hoặc dùng public port Vast.ai). Trên MacBook chỉ cần đổi link Tunnel là chạy ngay.

#### 5.2. Cẩm nang xử lý nhanh 5 lỗi hay gặp trên Colab Free
1. **Colab tự ngắt phiên (sau 2–4h):** Do weights & avatar đã lưu trên Google Drive, chỉ cần chạy lại **Cell 1, Cell 6, Cell 7, Cell 8** (~2 phút) và dán link Tunnel mới vào Web UI MacBook.
2. **WebRTC kẹt `connecting` / màn hình đen:** Mạng Wi-Fi/4G chặn UDP. Thêm tài khoản TURN miễn phí (Metered Open Relay 50GB/tháng hoặc Cloudflare TURN free tier) vào `configs/app_config.yaml` và Cell 7.
3. **Lệch tiếng–hình (> ±80ms):** Kiểm tra lại video gốc đã ép cứng **25 FPS** (không phải VFR của iPhone) và audio gửi sang `/humanaudio` đúng **16000 Hz Mono**.
4. **Đọc sai số/thanh điệu:** Đảm bảo mọi text đi qua `voice/text_norm.py` và cắt câu `<= 28` từ.
5. **Tràn RAM/VRAM trên Colab:** Giữ `TTS_DEVICE=cpu`, `batch_size=4..8`, `max_session=1..2`, và video avatar gốc **không dài quá 60 giây**.

#### Checklist Nghiệm Thu Khâu 5
- [ ] `pytest tests/test_e2e_pipeline.py` chạy trên MacBook đạt **4/4 PASS**.
- [ ] Đã kiểm tra kịch bản reconnect sau khi restart Colab (chỉ cần chạy lại Cell 1, 6, 7, 8 và dán link mới vào UI).
- [ ] Đã có sẵn `deploy/vastai_start.sh` sẵn sàng nâng cấp lên GPU thuê khi cần.

---

## 5. MẪU HANDOFF PROMPT CHUẨN (Copy sang đoạn hội thoại mới để bắt đầu code)

Bạn chỉ cần mở 1 đoạn hội thoại mới tại workspace `/Users/macbookpro2020/ai-livestream-mvp`, đính kèm file [PLAN.md](./PLAN.md) (và tùy chọn [FLOW_DIAGRAM.md](./FLOW_DIAGRAM.md)) rồi gửi đoạn prompt sau:

```markdown
Tôi muốn tiếp tục triển khai dự án **AI Real-time Livestream 2D Talking Head (Demo 0 đồng: Google Colab Free T4 16GB + điều khiển từ MacBook)** theo đúng file kế hoạch chi tiết `master_implementation_plan.md` đính kèm.

### Ngữ cảnh hiện tại:
- Dự án đã được khởi tạo sẵn **Khâu 0** tại `/Users/macbookpro2020/ai-livestream-mvp` (có `.venv` riêng, tách biệt hoàn toàn khỏi các dự án khác) và đã push lên **GitHub Private**: `https://github.com/nhatbao2805/ai-livestream-mvp`.

### Nguyên tắc làm việc bắt buộc:
1. Kiểm tra nhanh trạng thái **Khâu 0** (xác nhận cấu trúc thư mục, `.venv`, `.env`), sau đó triển khai tuần tự từng Khâu: **Khâu 1 → Khâu 2 → Khâu 3 → Khâu 4 → Khâu 5**. Tuyệt đối không nhảy cóc.
2. Sau khi code xong mỗi Khâu, hãy dừng lại, hướng dẫn tôi chạy lệnh kiểm chứng thực tế trên MacBook/Colab và đối chiếu **Checklist Nghiệm Thu** của Khâu đó. Chỉ chuyển sang Khâu tiếp theo khi tôi xác nhận PASS.
3. Giữ nguyên chính xác cây thư mục (`ai-livestream-mvp/`), tên file, port (`8001` cho TTS, `8010` cho LiveTalking, `8080` cho MacBook Control UI), `AVATAR_ID=host_vn_01`, `VOICE_NAME=user_clone`, và API contract đã đặc tả trong Plan.
4. Máy local của tôi là **MacBook** (chỉ chạy web control + orchestrator nhẹ, không cài CUDA nặng ở local); toàn bộ inference GPU nặng chạy trong `notebooks/colab_livestream_demo.ipynb` trên Google Colab Free (T4 16GB).

### Yêu cầu ngay bây giờ:
Hãy đọc toàn bộ Plan đính kèm, kiểm tra nhanh **Khâu 0** tại `/Users/macbookpro2020/ai-livestream-mvp`, rồi bắt tay thực hiện ngay **Khâu 1** (`data/voice_ref/README.md` và `scripts/preprocess_audio.py`) và hướng dẫn tôi kiểm tra Checklist Nghiệm Thu Khâu 1 trước khi sang Khâu 2.
```
