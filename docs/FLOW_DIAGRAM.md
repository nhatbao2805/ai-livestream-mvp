# Sơ đồ Kiến trúc & Luồng Hệ thống — AI Livestream Avatar Thời Gian Thực (Demo 0đ)

> Tài liệu trực quan tách riêng khỏi [PLAN.md](./PLAN.md), giúp nắm toàn bộ kiến trúc 2 máy (MacBook + Google Colab Free T4), quy trình chuẩn hóa dữ liệu người thật, luồng hội thoại thời gian thực và lộ trình nghiệm thu từ Khâu 0 đến Khâu 5.

---

## 0. Sơ đồ Kiến trúc Tổng quan (Hình ảnh trực quan)

![Kiến Trúc Hệ Thống AI Livestream Avatar Thời Gian Thực](./system_architecture_flow.png)

---

## 1. Sơ đồ 1: Kiến trúc Tổng thể 2 Máy (MacBook ↔ Cloudflare ↔ Colab Free T4)

```mermaid
flowchart LR
    subgraph MAC["1. Máy MacBook Local (0% GPU · .venv)"]
        UI["Giao diện Điều khiển Web (:8080) — Chế độ 1: Đọc kịch bản | Chế độ 2: Comment"]
        ORCH["Bộ Điều phối AI (LLM) — orchestrator/llm_responder.py"]
        PLAYER["Khung Phát WebRTC (Chrome) — Video 25 FPS 720p + Âm thanh"]
    end

    subgraph NET["2. Cầu nối Mạng (Miễn phí 0đ)"]
        CF["Cloudflare Tunnel — cloudflared (*.trycloudflare.com)"]
        ICE["Luồng Media WebRTC (UDP) — STUN Google + TURN Dự phòng"]
    end

    subgraph COLAB["3. Google Colab Free (GPU NVIDIA T4 16GB)"]
        TTS["Dịch vụ Giọng đọc VieNeu-TTS (:8001) — voice/tts_service.py (CPU/ONNX, 0GB VRAM)"]
        BRIDGE["Cầu Đồng bộ Âm thanh — avatar/custom_tts_client.py (16kHz Mono PCM)"]
        AVT["LiveTalking + MuseTalk 1.5 (:8010) — FP16 ~5.3GB VRAM, WebRTC aiortc"]
    end

    subgraph EXT["4. Lưu trữ & API Ngoài"]
        GDRIVE["Kho Google Drive (~5.5 GB) — Trọng số AI + host_vn_01 + ref_clean.wav"]
        GEMINI["Gemini API Free — Não bộ AI Livestreamer"]
    end

    UI -->|"Comment khán giả"| ORCH
    ORCH <-->|"HTTPS JSON"| GEMINI
    UI -->|"Gửi văn bản / Ngắt lời"| CF
    ORCH -->|"Gửi câu trả lời ngắn"| CF
    CF -->|"REST POST /tts"| TTS
    CF <-->|"Tín hiệu WebRTC SDP"| AVT
    TTS -->|"File WAV 24/48kHz"| BRIDGE
    BRIDGE -->|"POST /humanaudio (16kHz PCM)"| AVT
    AVT -->|"Phát luồng 25 FPS + Tiếng"| ICE
    ICE -->|"Hiển thị trực tiếp"| PLAYER
    GDRIVE -.->|"Nạp sẵn Cell 1 (~2 phút khởi động)"| TTS
    GDRIVE -.->|"Nạp sẵn Cell 1 (Không tải lại)"| AVT
```

---

## 2. Sơ đồ 2: Quy trình Chuẩn bị Dữ liệu Người Thật (Thực hiện 1 lần duy nhất)

```mermaid
flowchart TD
    START(["Bắt đầu: Chuẩn bị Dữ liệu Người Thật"])

    subgraph VOICE_PIPE["Nhánh A: Giọng nói thật (Khâu 1)"]
        V1["Thu âm gốc: data/voice_ref/raw_sample.m4a (6-10s đọc rõ 6 thanh điệu)"]
        V2["Chạy scripts/preprocess_audio.py (FFmpeg Mono + -18 LUFS + Silero VAD cắt khoảng lặng)"]
        V3["Đầu ra: ref_clean.wav (48kHz PCM 16-bit) + ref_clean.txt (Văn bản chuẩn 100%)"]
        V1 --> V2 --> V3
    end

    subgraph AVATAR_PIPE["Nhánh B: Video ngồi livestream (Khâu 3)"]
        A1["Quay video gốc: data/avatar_ref/raw_host.mp4 (30-60s, khép miệng, ánh sáng đều)"]
        A2["Chạy scripts/preprocess_video.py (FFmpeg ép đúng 25 FPS, 720p, bỏ tiếng -an)"]
        A3["Chạy genavatar_musetalk.py trên Colab T4 (~2 phút / chỉ chạy 1 lần)"]
        A4["Đầu ra: avatars/host_vn_01/ (full_imgs/, coords.pkl, mask_coords_list.pkl)"]
        A1 --> A2 --> A3 --> A4
    end

    CACHE[("Lưu vĩnh viễn vào Kho Google Drive: /MyDrive/ai-livestream-cache/")]
    READY(["Sẵn sàng chạy Livestream hàng ngày (Khởi động lại Colab chỉ mất ~2 phút)"])

    START --> V1
    START --> A1
    V3 --> CACHE
    A4 --> CACHE
    CACHE --> READY
```

---

## 3. Sơ đồ 3: Luồng chạy Livestream Thời gian thực từng Mili-giây (3 Chế độ)

```mermaid
sequenceDiagram
    autonumber
    actor User as Người dùng / Khán giả (MacBook :8080)
    participant Orch as Bộ Điều phối (llm_responder.py)
    participant Gemini as Gemini API Free
    participant TTS as VieNeu-TTS (Colab :8001)
    participant Bridge as Cầu Âm thanh (16kHz PCM)
    participant Live as LiveTalking + MuseTalk 1.5 (Colab :8010)

    Note over User,Live: Kết nối ban đầu: WebRTC SDP qua Cloudflare Tunnel -> Chạy nền Idle-loop 25 FPS liên tục

    rect rgb(239, 246, 255)
        Note over User,Live: CHẾ ĐỘ 1 — ĐỌC KỊCH BẢN TRỰC TIẾP (Echo)
        User->>TTS: Gõ văn bản tiếng Việt + bấm "Nói ngay" (POST /tts)
        TTS->>TTS: Chuẩn hóa soe-vinorm + tách câu + sinh WAV (~200-400ms)
        TTS->>Bridge: Trả file WAV 24/48kHz (giọng thật user_clone)
        Bridge->>Live: Đổi mẫu 16kHz Mono PCM -> POST /humanaudio
        Live->>Live: Whisper-Tiny + MuseTalk 1.5 UNet FP16 (640 mẫu/khung @ 25 FPS)
        Live-->>User: Phát WebRTC Video khớp môi + Tiếng (Độ lệch tiếng-hình <= +-50ms)
    end

    rect rgb(236, 253, 245)
        Note over User,Live: CHẾ ĐỘ 2 — AI LIVESTREAMER TỰ TRẢ LỜI COMMENT
        User->>Orch: Gửi comment khán giả ("Shop ơi áo này còn size M không?")
        Orch->>Gemini: Gửi kịch bản tính cách Livestreamer + Comment (~300-600ms)
        Gemini-->>Orch: Trả lời ngắn gọn 1-2 câu tự nhiên tiếng Việt
        Orch->>TTS: POST /tts (Văn bản câu trả lời)
        TTS->>Bridge: File WAV giọng thật user_clone
        Bridge->>Live: POST /humanaudio (16kHz Mono PCM)
        Live-->>User: Avatar tự động trả lời khán giả trực tiếp trên khung WebRTC
    end

    rect rgb(254, 242, 242)
        Note over User,Live: LUỒNG NGẮT LỜI TỨC THÌ (Interrupt < 500ms)
        User->>Live: Bấm nút "Dừng nói" hoặc gửi câu mới bật interrupt=true
        Live->>Live: Xả sạch hàng đợi âm thanh/khung hình (POST /interrupt)
        Live-->>User: Chuyển mượt về trạng thái nghỉ chớp mắt (< 500ms)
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

    P4["Khâu 4: Giao diện Web (:8080) + Gemini API Free trên MacBook"]
    P5["Khâu 5: Kiểm thử đầu-cuối (test_e2e_pipeline.py) + Nghiệm thu Demo 0đ"]
    G5{"Cổng kiểm duyệt MVP: Demo 0đ chạy mượt Chế độ 1, Chế độ 2 & Ngắt lời?"}

    MVP_OK(["HOÀN THÀNH BẢN DEMO SƠ KHẢO 0 ĐỒNG"])

    UP_SIMLI["Nhánh Nâng cấp A (Nhàn nhất): Chuyển Avatar sang Simli API (~$10/tháng, ~150ms)"]
    UP_VAST["Nhánh Nâng cấp B (Tự chủ 100%): Chạy deploy/vastai_start.sh trên Vast.ai RTX 4090 (~$0.3/giờ)"]

    P0 --> P1 --> P2 --> G2
    G2 -->|"CHƯA ĐẠT: Chỉnh mẫu thu âm / Chuẩn hóa chữ"| P1
    G2 -->|"ĐẠT (PASS)"| P3 --> G3
    G3 -->|"CHƯA ĐẠT: Kiểm tra STUN/TURN, FP16, 16kHz"| P3
    G3 -->|"ĐẠT (PASS)"| P4 --> P5 --> G5
    G5 -->|"CHƯA ĐẠT: Xử lý theo Cẩm nang sự cố"| P4
    G5 -->|"ĐẠT (PASS)"| MVP_OK

    MVP_OK -.->|"Khi cần chạy 24/7 không lo Colab ngắt"| UP_SIMLI
    MVP_OK -.->|"Khi cần toàn quyền dữ liệu & thương mại hóa"| UP_VAST
```

---

## 5. Bảng Chú giải Nhanh (Màu sắc, Cổng Port, Giao thức & Định danh)

| Hạng mục | Giá trị chuẩn hóa | Vai trò trong hệ thống |
| :--- | :--- | :--- |
| **Màu Xanh Dương** (Máy MacBook) | Cổng `:8080` | Giao diện Điều khiển Web & Bộ Điều phối chạy trên MacBook (`.venv` riêng, 0% GPU). |
| **Màu Vàng / Cam** (Cầu nối & Âm thanh) | `cloudflared` / `16kHz PCM` | Cầu nối HTTPS Tunnel 0đ (`*.trycloudflare.com`) và luồng âm thanh chuẩn 16kHz Mono PCM. |
| **Màu Xanh Lá** (Colab Free GPU T4) | Cổng `:8001` & `:8010` | `:8001` là `VieNeu-TTS` (CPU/ONNX); `:8010` là `LiveTalking + MuseTalk 1.5` (FP16 ~5.3 GB / 15.36 GB VRAM). |
| **Màu Xanh Ngọc** (Luồng WebRTC) | UDP / STUN / TURN | Luồng video 25 FPS 720p + âm thanh thời gian thực truyền trực tiếp về trình duyệt Chrome. |
| **Màu Tím** (Lưu trữ & API ngoài) | Google Drive & Gemini | Lưu trọng số AI (~5.5 GB) + avatar để khởi động lại nhanh; Gemini API Free trả lời comment. |
| **Định danh chuẩn** | `host_vn_01` / `user_clone` | Tên thư mục avatar (`AVATAR_ID`) và tên giọng mẫu (`VOICE_NAME`) dùng chung xuyên suốt 5 khâu. |
| **Chi phí Nâng cấp (Tham khảo)** | `\$10/tháng` hoặc `~\$0.3/giờ` | Chuyển từ Demo 0đ sang **Simli** (nhàn, ~150ms) hoặc **Vast.ai RTX 4090** (tự chủ 100%, chạy 24/7). |
