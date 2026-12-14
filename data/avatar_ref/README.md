# Hướng Dẫn Quay Video Mẫu & Tạo Avatar Livestream (`data/avatar_ref/`)

> Thuộc **Khâu 3** của dự án `ai-livestream-mvp` (Avatar ID mặc định: `host_vn_01`, phục vụ `MuseTalk 1.5` + `LiveTalking` chạy GPU trên Google Colab Free T4 16GB).

---

## 1. Quy Chuẩn Quay Video Mẫu (`data/avatar_ref/raw_host.mp4`)

- **Thời lượng:** Quay đúng **`30–60 giây`** (**tuyệt đối không vượt quá `60 giây`** để tránh tràn **12.7 GB System RAM** trên Google Colab Free khi `LiveTalking` nạp toàn bộ frame ảnh avatar vào bộ nhớ).
- **Vị trí camera:** Đặt điện thoại cố định trên **tripod ngang tầm mắt** (không cầm tay, không rung lắc khung hình).
- **Ánh sáng:** Ánh sáng **đều mặt** từ phía trước (tránh ngược sáng, tránh bóng đổ gắt một bên mặt hoặc đèn nhấp nháy).
- **Phông nền & khung hình:** Phông nền **tĩnh hoàn toàn** (không người đi lại, không rèm bay/quạt quay phía sau); lấy khung hình trung cảnh từ ngực trở lên (giống tư thế ngồi livestream thật).
- **Lưu file gốc:** Chuyển video từ điện thoại sang MacBook và lưu thành:
  - `data/avatar_ref/raw_host.mp4`

---

## 2. Quy Tắc Vàng Cho MuseTalk 1.5 (Idle-Loop & Lip-Sync Chuẩn)

MuseTalk 1.5 sẽ tổng hợp vùng miệng đè lên video gốc khi AI nói, và lặp lại chính video gốc khi AI im lặng (idle-loop). Để hình ảnh tự nhiên và không bị méo miệng:

1. **Miệng khép tự nhiên (Silent / Closed Mouth):** Giữ **miệng khép nhẹ tự nhiên suốt 100% thời lượng video** — không nói chuyện, không mấp máy môi, không cười hở răng.
2. **Biểu cảm tự nhiên:** Chớp mắt và thở nhẹ bình thường như đang lắng nghe khán giả.
3. **Không đưa tay che mặt:** Tuyệt đối **không đưa tay lên mặt, cằm, miệng** hoặc đưa sản phẩm chắn ngang khuôn mặt trong lúc quay.
4. **Giới hạn góc xoay đầu:** Giữ góc xoay đầu trong khoảng **`±15°`**, nhìn thẳng vào ống kính camera (không cúi gằm mặt hoặc quay nghiêng góc chết).
5. **Khớp điểm đầu–cuối cho Idle-Loop:** Giữ **tư thế đầu, vai và ánh mắt ở giây đầu tiên (giây 0) và giây cuối cùng gần như giống hệt nhau** để khi video lặp vòng trên livestream không bị giật khung.

---

## 3. Chạy Script Tiền Xử Lý Video (`scripts/preprocess_video.py`)

### 3.1. Chuẩn hóa video trên MacBook (Local — không cần GPU)

Từ thư mục gốc `/Users/macbookpro2020/ai-livestream-mvp`, chạy lệnh sau để ép chuẩn **`25 FPS` (CFR)**, độ phân giải **`<= 720p`** và xóa track âm thanh (**`-an`**):

```bash
python scripts/preprocess_video.py \
  --input data/avatar_ref/raw_host.mp4 \
  --output data/avatar_ref/processed_host_25fps.mp4 \
  --avatar_id host_vn_01 \
  --fps 25 \
  --max_height 720 \
  --max_sec 60.0
```

### 3.2. Chuẩn hóa & Tạo Cache Avatar trên Google Colab Free T4 (`--run_genavatar`)

Trên Google Colab (Cell 5 của `notebooks/colab_livestream_demo.ipynb`), chạy thêm cờ `--run_genavatar` (và `--skip_if_exists` để tự bỏ qua nếu cache avatar trên Google Drive đã tồn tại):

```bash
python scripts/preprocess_video.py \
  --input data/avatar_ref/raw_host.mp4 \
  --output data/avatar_ref/processed_host_25fps.mp4 \
  --avatar_id host_vn_01 \
  --max_height 720 \
  --bbox_shift 0 \
  --livetalking_dir /content/LiveTalking \
  --run_genavatar \
  --skip_if_exists
```

**Kết quả đầu ra:**
- Tệp video chuẩn hóa `data/avatar_ref/processed_host_25fps.mp4`: **25 FPS CFR (`25/1`)**, chiều cao **`<= 720p`**, không có audio stream (`-an`), mã hóa `H.264 (libx264)`, `yuv420p`, `crf 18`, `+faststart`.
- Khi bật `--run_genavatar`: thư mục cache `/content/LiveTalking/data/avatars/host_vn_01/` chứa đầy đủ `full_imgs/` (không rỗng), `coords.pkl` (và `mask_coords_list.pkl` nếu có).
- Báo cáo JSON trên stdout gồm `status: "OK"`, thông số `ffprobe` (`r_frame_rate`, `fps`, `width`, `height`, `has_audio`, `duration_sec`), danh sách `warnings` (nếu vượt `max_sec`) và trạng thái cache avatar.

---

## 4. Checklist Nghiệm Thu Khâu 3

- [ ] `ffprobe` xác nhận `processed_host_25fps.mp4` đúng `25/1` FPS, `height <= 720`, không có audio stream; thư mục `data/avatars/host_vn_01/` có đủ `full_imgs/` và `coords.pkl`.
- [ ] Chạy đồng thời Cell 6 + 7 + 8 liên tục 5 phút: `nvidia-smi` giữ VRAM `< 10,000 MiB`, không OOM.
- [ ] Mở WebRTC từ Chrome trên MacBook thấy người thật ngồi idle-loop mượt (`>= 20–25 FPS`), không màn hình đen.
- [ ] Test câu âm bật môi (*"Bốn phương mười hướng, mua bún bò buổi sáng bốn mươi nghìn đồng"*): lệch tiếng–hình trong `±50ms`, môi khép rõ âm `b/p/m`, tròn môi `o/ô/u`, lệnh Interrupt dừng nói trong `< 500ms`.
