# AI Livestream MVP (Real-time 2D Talking Head + Vietnamese Voice Cloning)

Dự án **Demo 0 đồng** xây dựng hệ thống **Livestream AI người thật thời gian thực** kết hợp:
- **AI Giọng đọc tiếng Việt clone từ giọng thật:** `VieNeu-TTS` (port `8001`)
- **Avatar 2D cử động khớp môi thời gian thực:** `MuseTalk 1.5` + `LiveTalking` WebRTC (port `8010`, chạy trên Google Colab Free GPU T4 16GB)
- **Web Control UI & Gemini Free LLM Orchestrator:** Chạy siêu nhẹ trực tiếp trên MacBook (port `8080`, không cài PyTorch/CUDA tại local)

---

## Khởi chạy nhanh trên MacBook (3 bước)

### Bước 1: Tạo môi trường ảo `.venv` riêng & cài thư viện nhẹ
```bash
cd /Users/macbookpro2020/ai-livestream-mvp
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mac.txt
```

### Bước 2: Cấu hình `.env`
```bash
cp .env.example .env
```
Điền 2 thông tin chính vào `.env`:
1. `GEMINI_API_KEY`: Lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/).
2. `COLAB_LIVETALKING_URL`: Dán link `https://xxxx.trycloudflare.com` xuất hiện sau khi chạy Notebook `notebooks/colab_livestream_demo.ipynb` trên Google Colab Free.

### Bước 3: Chạy Web Control UI trên MacBook
```bash
source .venv/bin/activate
uvicorn orchestrator.llm_responder:app --host 127.0.0.1 --port 8080 --reload
```
Mở trình duyệt tại **http://127.0.0.1:8080** để kết nối WebRTC, đọc kịch bản (Mode 1) hoặc để Gemini tự trả lời comment livestream (Mode 2).

---

## Cấu trúc thư mục dự án

```text
ai-livestream-mvp/
├── .env.example                     # Biến môi trường mẫu
├── .gitignore                       # Chặn commit .env, weights/, *.wav, *.mp4
├── README.md                        # Tài liệu khởi chạy
├── requirements-mac.txt             # Dependencies nhẹ chạy trên MacBook
├── THIRD_PARTY_LICENSES.txt         # Ghi nhận bản quyền MIT / Apache 2.0
├── configs/
│   └── app_config.yaml              # Cấu hình audio/video/WebRTC/Gemini persona
├── data/
│   ├── voice_ref/                   # Khâu 1: Dữ liệu giọng mẫu (không commit audio)
│   └── avatar_ref/                  # Khâu 3: Video ngồi livestream mẫu (không commit video)
├── scripts/                         # Script tiền xử lý audio & video (FFmpeg/VAD)
├── voice/                           # Khâu 2: Text normalization + VieNeu-TTS FastAPI (:8001)
├── avatar/                          # Khâu 3: Adapter nối LiveTalking -> TTS
├── notebooks/                       # Khâu 3: Colab Free T4 16GB notebook
├── orchestrator/                    # Khâu 4: FastAPI + Gemini Free LLM (:8080)
├── web/                             # Khâu 4: Giao diện điều khiển WebRTC (0-build HTML/JS)
├── tests/                           # Khâu 5: Kiểm thử E2E pipeline
├── deploy/                          # Khâu 5: Script nâng cấp Vast.ai RTX 4090 (~$0.3/h)
└── docs/                            # Tài liệu thiết kế & nghiệm thu
```

## Bản quyền & Quyền riêng tư
Xem chi tiết bản quyền mã nguồn mở tại `THIRD_PARTY_LICENSES.txt`. Mọi file audio/video gốc của người thật đều được loại trừ khỏi Git trong `.gitignore`.
