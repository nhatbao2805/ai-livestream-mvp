# Hướng Dẫn Thu Âm & Tiền Xử Lý Giọng Thật (`data/voice_ref/`)

> Thuộc **Khâu 1** của dự án `ai-livestream-mvp` (Voice ID mặc định: `user_clone`, phục vụ `VieNeu-TTS` ở Khâu 2).

---

## 1. Quy Chuẩn Thu Âm Mẫu

- **Thiết bị & khoảng cách:** Dùng micro rời hoặc iPhone/MacBook đặt cách miệng **`15–20 cm`**.
- **Góc đặt micro:** Đặt **lệch trục `30°`** so với hướng miệng để tránh âm bật hơi (`p/b` plosives).
- **Môi trường:** Phòng đóng kín cửa, **tắt quạt, tắt điều hòa** và các nguồn ồn nền (hạn chế tiếng vang phòng).
- **Quy trình chọn take:** Thu **3 lần** với tốc độ nói tự nhiên như khi livestream, sau đó chọn **1 đoạn dài `6–8 giây`** sạch nhất và lưu thành:
  - `data/voice_ref/raw_sample.m4a` *(hoặc `data/voice_ref/raw_sample.wav`)*

---

## 2. Kịch Bản Đọc Mẫu Chuẩn (Đủ 6 Thanh Điệu Tiếng Việt)

Đọc nguyên văn câu sau (~7–8 giây, bao phủ đủ 6 thanh điệu: ngang, huyền, sắc, hỏi, ngã, nặng):

> Xin chào mọi người đang xem buổi phát trực tiếp hôm nay, mình sẽ chia sẻ những thông tin hữu ích và giải đáp ngay mọi thắc mắc của các bạn nhé.

---

## 3. Tạo File Transcript (`data/voice_ref/ref_transcript.txt`)

Tạo tệp `data/voice_ref/ref_transcript.txt` chứa **chính xác 100%** nội dung bạn đã đọc, mã hóa **UTF-8**, chuẩn **Unicode NFC** (không xuống dòng thừa, không sai dấu câu hay từ ngữ so với bản thu).

Nếu đọc đúng nguyên văn kịch bản ở Mục 2, có thể tạo nhanh tệp chuẩn UTF-8 NFC bằng lệnh:

```bash
python3 -c 'import unicodedata, pathlib; s = "Xin chào mọi người đang xem buổi phát trực tiếp hôm nay, mình sẽ chia sẻ những thông tin hữu ích và giải đáp ngay mọi thắc mắc của các bạn nhé.\n"; pathlib.Path("data/voice_ref/ref_transcript.txt").write_text(unicodedata.normalize("NFC", s), encoding="utf-8")'
```

---

## 4. Chạy Script Tiền Xử Lý Âm Thanh (`scripts/preprocess_audio.py`)

Từ thư mục gốc `/Users/macbookpro2020/ai-livestream-mvp`, chạy lệnh:

```bash
python scripts/preprocess_audio.py \
  --input data/voice_ref/raw_sample.m4a \
  --output data/voice_ref/ref_clean.wav \
  --sr 48000 \
  --target-lufs -18.0 \
  --max-sec 8.5
```

*(Nếu tệp thu âm gốc là `.wav`, thay `--input data/voice_ref/raw_sample.wav`.)*

**Kết quả đầu ra:**
- Tệp sạch `data/voice_ref/ref_clean.wav`: Mono 16-bit PCM, `48000 Hz`, đã lọc ù nền `< 80 Hz`, chuẩn hóa `-18.0 LUFS` (`TP=-1.5`, `LRA=11`) và cắt khoảng lặng đầu/cuối bằng **Silero VAD** (báo lỗi nếu `< 3.0s`, cắt mềm tại điểm kết thúc lời nói gần nhất nếu `> 8.5s`).
- Báo cáo JSON trên stdout gồm `duration_sec`, `sample_rate`, `peak_dbfs`, `status: "OK"`.

---

## 5. Checklist Nghiệm Thu Khâu 1

- [ ] Có đủ `data/voice_ref/raw_sample.m4a` (hoặc `.wav`) và `data/voice_ref/ref_transcript.txt` khớp 100% nội dung đã đọc (UTF-8, Unicode NFC).
- [ ] Chạy `scripts/preprocess_audio.py` trả về `status: OK`, không lỗi.
- [ ] Nghe lại `data/voice_ref/ref_clean.wav`: dài `5–8.5s`, Mono 48kHz, âm lượng đều, không tiếng quạt/vang, không mất chữ đầu/cuối.
