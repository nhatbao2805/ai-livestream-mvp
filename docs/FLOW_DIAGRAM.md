# Sơ đồ Kiến trúc & Luồng Hệ thống — AI Real-Time Livestream Avatar (0đ MVP)

> Tài liệu trực quan tách riêng khỏi [PLAN.md](./PLAN.md), giúp nắm toàn bộ kiến trúc 2 máy (MacBook + Google Colab Free T4), quy trình chuẩn hóa dữ liệu người thật, luồng hội thoại real-time và lộ trình nghiệm thu từ Khâu 0 đến Khâu 5.

---

## 0. Sơ đồ Kiến trúc Tổng quan (Hình ảnh trực quan)

![AI Real-Time Livestream Avatar — System Architecture](./system_architecture_flow.png)

---

## 1. Sơ đồ 1: Kiến trúc Tổng thể 2 Máy (MacBook ↔ Cloudflare ↔ Colab Free T4)

```mermaid
flowchart LR
    subgraph MAC["1. MacBook Local (0% GPU · .venv)"]
        UI["Web Control UI (:8080) — Mode 1: Đọc kịch bản | Mode 2: Comment"]
        ORCH["LLM Orchestrator — orchestrator/llm_responder.py"]
        PLAYER["Chrome WebRTC Player — Video 25 FPS 720p + Audio"]
    end

    subgraph NET["2. Cầu nối Mạng (0đ)"]
        CF["Cloudflare Quick Tunnel — cloudflared (*.trycloudflare.com)"]
        ICE["WebRTC Media Path (UDP) — STUN Google + TURN Dự phòng"]
    end

    subgraph COLAB["3. Google Colab Free (NVIDIA T4 16GB)"]
        TTS["VieNeu-TTS Service (:8001) — voice/tts_service.py (CPU/ONNX, 0GB VRAM)"]
        BRIDGE["Audio Sync Bridge — avatar/custom_tts_client.py (16kHz Mono PCM)"]
        AVT["LiveTalking + MuseTalk 1.5 (:8010) — FP16 ~5.3GB VRAM, aiortc WebRTC"]
    end

    subgraph EXT["4. Lưu trữ & API Ngoài"]
        GDRIVE["Google Drive Cache (~5.5 GB) — Weights + host_vn_01 + ref_clean.wav"]
        GEMINI["Gemini API (Free Tier) — Não bộ AI Livestreamer"]
    end

    UI -->|"Comment khán giả"| ORCH
    ORCH <-->|"HTTPS JSON"| GEMINI
    UI -->|"POST Text / Interrupt"| CF
    ORCH -->|"POST Câu trả lời ngắn"| CF
    CF -->|"REST POST /tts"| TTS
    CF <-->|"WebRTC SDP Signaling"| AVT
    TTS -->|"WAV 24/48kHz"| BRIDGE
    BRIDGE -->|"POST /humanaudio (16kHz PCM)"| AVT
    AVT -->|"Stream 25 FPS + Audio"| ICE
    ICE -->|"Hiển thị Real-time"| PLAYER
    GDRIVE -.->|"Mount Cell 1 (2 phút khởi động)"| TTS
    GDRIVE -.->|"Mount Cell 1 (Không tải lại)"| AVT
```

---

## 2. Sơ đồ 2: Quy trình Chuẩn bị Dữ liệu Người Thật (Thực hiện 1 lần duy nhất)

```mermaid
flowchart TD
    START(["Bắt đầu: Chuẩn bị Dữ liệu Người Thật"])

    subgraph VOICE_PIPE["Nhánh A: Giọng nói thật (Khâu 1)"]
        V1["Thu âm gốc: data/voice_ref/raw_sample.m4a (6-10s đọc rõ 6 thanh điệu)"]
        V2["scripts/preprocess_audio.py (FFmpeg Mono + -18 LUFS + Silero VAD cắt khoảng lặng)"]
        V3["Output: ref_clean.wav (48kHz PCM 16-bit) + ref_clean.txt (Transcript chuẩn 100%)"]
        V1 --> V2 --> V3
    end

    subgraph AVATAR_PIPE["Nhánh B: Video ngồi livestream (Khâu 3)"]
        A1["Quay video gốc: data/avatar_ref/raw_host.mp4 (30-60s, khép miệng, ánh sáng đều)"]
        A2["scripts/preprocess_video.py (FFmpeg ép đúng 25 FPS, 720p, bỏ audio -an)"]
        A3["Chạy genavatar_musetalk.py trên Colab T4 (~2 phút / 1 lần duy nhất)"]
        A4["Output: avatars/host_vn_01/ (full_imgs/, coords.pkl, mask_coords_list.pkl)"]
        A1 --> A2 --> A3 --> A4
    end

    CACHE[("Lưu vĩnh viễn vào Google Drive Cache: /MyDrive/ai-livestream-cache/")]
    READY(["Sẵn sàng chạy Livestream hàng ngày (Khởi động lại Colab chỉ mất ~2 phút)"])

    START --> V1
    START --> A1
    V3 --> CACHE
    A4 --> CACHE
    CACHE --> READY
```

---

## 3. Sơ đồ 3: Luồng chạy Real-time Livestream từng Mili-giây (3 Chế độ)

```mermaid
sequenceDiagram
    autonumber
    actor User as Người dùng / Khán giả (MacBook :8080)
    participant Orch as Orchestrator (llm_responder.py)
    participant Gemini as Gemini API (Free Tier)
    participant TTS as VieNeu-TTS (Colab :8001)
    participant Bridge as Audio Bridge (16kHz PCM)
    participant Live as LiveTalking + MuseTalk 1.5 (Colab :8010)

    Note over User,Live: Kết nối ban đầu: WebRTC SDP qua Cloudflare Tunnel -> Idle-loop 25 FPS chạy nền liên tục

    rect rgb(239, 246, 255)
        Note over User,Live: MODE 1 — ĐỌC KỊCH BẢN TRỰC TIẾP (Echo Mode)
        User->>TTS: Gõ văn bản tiếng Việt + bấm "Nói ngay" (POST /tts)
        TTS->>TTS: Chuẩn hóa soe-vinorm + tách câu + sinh WAV (~200-400ms)
        TTS->>Bridge: Trả file WAV 24/48kHz (giọng user_clone)
        Bridge->>Live: Resample 16kHz Mono PCM -> POST /humanaudio
        Live->>Live: Whisper-Tiny + MuseTalk 1.5 UNet FP16 (640 mẫu/frame @ 25 FPS)
        Live-->>User: Stream WebRTC Video khớp môi + Audio (Độ lệch A/V <= +-50ms)
    end

    rect rgb(236, 253, 245)
        Note over User,Live: MODE 2 — AI LIVESTREAMER TỰ TRẢ LỜI COMMENT
        User->>Orch: Gửi comment khán giả ("Shop ơi áo này còn size M không?")
        Orch->>Gemini: Gửi System Prompt Livestreamer + Comment (~300-600ms)
        Gemini-->>Orch: Trả lời ngắn 1-2 câu tự nhiên tiếng Việt
        Orch->>TTS: POST /tts (Văn bản câu trả lời)
        TTS->>Bridge: WAV giọng thật user_clone
        Bridge->>Live: POST /humanaudio (16kHz Mono PCM)
        Live-->>User: Avatar tự động trả lời khán giả trên khung WebRTC
    end

    rect rgb(254, 242, 242)
        Note over User,Live: LUỒNG NGẮT LỜI TỨC THÌ (Barge-in / Interrupt < 500ms)
        User->>Live: Bấm nút "Dừng nói" hoặc gửi câu mới có interrupt=true
        Live->>Live: Xả hàng đợi audio/frame (POST /interrupt)
        Live-->>User: Chuyển mượt về Idle-loop khép miệng chớp mắt (< 500ms)
    end
```

---

## 4. Sơ đồ 4: Lộ trình Thực thi (Khâu 0 → Khâu 5) & Nhánh Nâng cấp Thương mại

```mermaid
flowchart TD
    P0["Khâu 0: Khởi tạo Repo ai-livestream-mvp (MacBook + GitHub Private)"]
    P1["Khâu 1: Thu âm giọng thật + scripts/preprocess_audio.py (48kHz, -18 LUFS)"]
    P2["Khâu 2: Module VieNeu-TTS (:8001) + soe-vinorm + test_voice.py"]
    G2{"Cổng kiểm duyệt Khâu 2: 10 câu tiếng Việt đạt chuẩn & RTF <= 0.8?"}

    P3["Khâu 3: Quay video 30-60s + preprocess_video.py (25 FPS) + Colab Notebook 8 Cell"]
    G3{"Cổng kiểm duyệt Khâu 3: VRAM < 10GB, WebRTC >= 20 FPS, khớp âm b/p/m/o/u?"}

    P4["Khâu 4: Web Control UI (:8080) + Gemini Free Orchestrator trên MacBook"]
    P5["Khâu 5: Test E2E (test_e2e_pipeline.py) + Nghiệm thu Demo 0đ"]
    G5{"Cổng kiểm duyệt MVP: Demo 0đ chạy ổn định cả Mode 1, Mode 2 & Interrupt?"}

    MVP_OK(["HOÀN THÀNH DEMO SƠ KHẢO 0 ĐỒNG"])

    UP_SIMLI["Nhánh Nâng cấp A (Nhàn nhất): Chuyển Avatar sang Simli API (~$10/tháng, ~150ms)"]
    UP_VAST["Nhánh Nâng cấp B (Tự chủ 100%): Chạy deploy/vastai_start.sh trên Vast.ai RTX 4090 (~$0.3/giờ)"]

    P0 --> P1 --> P2 --> G2
    G2 -->|"FAIL: Chỉnh lại mẫu âm / TextNorm"| P1
    G2 -->|"PASS"| P3 --> G3
    G3 -->|"FAIL: Kiểm tra STUN/TURN, FP16, 16kHz"| P3
    G3 -->|"PASS"| P4 --> P5 --> G5
    G5 -->|"FAIL: Sửa lỗi theo Cẩm nang Troubleshooting"| P4
    G5 -->|"PASS"| MVP_OK

    MVP_OK -.->|"Khi cần chạy 24/7 không lo Colab ngắt"| UP_SIMLI
    MVP_OK -.->|"Khi cần toàn quyền dữ liệu & thương mại hóa"| UP_VAST
```

---

## 5. Bảng Chú giải Nhanh (Màu sắc, Port, Giao thức & Định danh)

| Hạng mục | Giá trị chuẩn hóa | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **Màu Xanh Dương** (MacBook Local) | Port `:8080` | Web Control UI & Orchestrator chạy trên MacBook (`.venv` riêng, 0% GPU). |
| **Màu Vàng / Cam** (Network & Audio) | `cloudflared` / `16kHz PCM` | Cầu nối HTTPS Tunnel 0đ (`*.trycloudflare.com`) và luồng audio chuẩn 16kHz Mono PCM. |
| **Màu Xanh Lá** (Colab T4 GPU) | Port `:8001` & `:8010` | `:8001` là `VieNeu-TTS` (CPU/ONNX); `:8010` là `LiveTalking + MuseTalk 1.5` (FP16 ~5.3 GB / 15.36 GB VRAM). |
| **Màu Xanh Ngọc** (WebRTC Media) | UDP / STUN / TURN | Luồng video 25 FPS 720p + audio thời gian thực truyền trực tiếp về trình duyệt Chrome. |
| **Màu Tím** (Cache & External API) | Google Drive & Gemini | Lưu weights (~5.5 GB) + avatar để khởi động lại nhanh; Gemini API Free trả lời comment. |
| **Định danh chuẩn** | `host_vn_01` / `user_clone` | Tên thư mục avatar (`AVATAR_ID`) và tên giọng mẫu (`VOICE_NAME`) dùng chung xuyên suốt 5 khâu. |
| **Chi phí Nâng cấp (Tham khảo)** | `\$10/tháng` hoặc `~\$0.3/giờ` | Chuyển từ Demo 0đ sang **Simli** (nhàn, ~150ms) hoặc **Vast.ai RTX 4090** (tự chủ 100%, chạy 24/7). |
