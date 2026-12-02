# Hệ thống web điểm danh và giám sát hiện diện bằng nhận diện khuôn mặt

> Bài tập lớn môn **Thực hành chuyên ngành** – Chủ đề 5: *Xây dựng phần mềm nhận dạng khuôn mặt*
> Trường Đại học Sư phạm Hà Nội 2 – Viện Công nghệ thông tin – Lớp **K49-CNTT**
> Giảng viên hướng dẫn: **Trần Tuấn Vinh**

## 1. Giới thiệu

Điểm danh thủ công tốn thời gian, dễ gian lận và không cho biết sinh viên có ở lại hết tiết học hay không. Dự án xây dựng một **ứng dụng web** dùng camera lớp học để:

- Nhận diện khuôn mặt sinh viên theo thời gian thực, **chỉ dùng CPU** (không cần GPU).
- **Giám sát hiện diện liên tục**: ghi từng khoảng thời gian sinh viên có mặt, phát hiện đến muộn, tạm vắng, rời lớp và quay lại, rồi tự chốt trạng thái cuối buổi.
- **Chống giả mạo** bằng ảnh in hoặc ảnh trên màn hình điện thoại (MiniFASNet).
- Bảo vệ dữ liệu sinh trắc: ghi nhận đồng ý, mã hóa vector khuôn mặt, nhật ký kiểm toán.
- Xuất báo cáo điểm danh ra **Excel**.

> Đây là phiên bản web, thay thế phiên bản Desktop (Tkinter + `face_recognition`) ban đầu của nhóm.

## 2. Thành viên và phân công

| STT | Họ và tên | MSSV | Vai trò | Công việc chính | Nhánh Git |
| :-- | :-- | :-- | :-- | :-- | :-- |
| 1 | Phạm Văn Cường (nhóm trưởng) | 237480201031 | Quản lý & Dữ liệu | Quản lý repo; thiết kế CSDL và ORM (`models.py`, `session.py`); xuất Excel; cấu hình hệ thống. | `feature/data-preparation` |
| 2 | Hoàng Mạnh Hùng | 237480201015 | Nhận diện (AI) | Phát hiện và nhận diện (`detector_recognizer.py`), lọc chất lượng (`quality.py`), so khớp (`matcher.py`), chống giả mạo (`antispoof.py`), hiệu chỉnh ngưỡng. | `feature/model-training` |
| 3 | Bùi Minh Đức | 237480201037 | UI/UX | Giao diện React: đăng nhập, dashboard, quét khuôn mặt, quản lý lớp; lớp vẽ khung Canvas. | `feature/ui-development` |
| 4 | Nguyễn Thị Thu Yên | 237480201030 | Tích hợp hệ thống | Luồng camera (`camera.py`), tracker, `AIWorker`, REST/WebSocket/MJPEG, bảo mật (`security.py`). | `feature/system-integration` |
| 5 | Trương Văn Tiến | 237480201028 | QA & Tài liệu | Thiết kế test case, kiểm thử tự động, kiểm thử với camera, viết báo cáo. | `feature/testing-documentation` |

## 3. Tính năng chính

| Nhóm | Chức năng |
| :-- | :-- |
| Tài khoản | Đăng nhập bằng mật khẩu băm Argon2, phiên JWT hạn 12 giờ |
| Quản lý | Lớp học, sinh viên, ghi danh, buổi học (giờ bắt đầu/kết thúc, thời gian ân hạn đi muộn, ngưỡng vắng mặt) |
| Đăng ký khuôn mặt | **Quét cả lớp một lần**, tích chọn từng khuôn mặt trên ảnh tĩnh và gán mã sinh viên; quét bổ sung; mỗi sinh viên nhiều mẫu |
| Nhận diện | Video trực tiếp kèm khung, tên, độ tin cậy; bỏ phiếu theo track qua nhiều khung hình; chỉnh ngưỡng ngay trên giao diện |
| Hiện diện | Ghi từng khoảng hiện diện, tính tỷ lệ có mặt, chốt trạng thái cuối buổi, giảng viên **sửa tay** khi cần |
| An toàn | Cảnh báo giả mạo kèm ảnh bằng chứng, bản ghi đồng ý, nhật ký kiểm toán, xóa mẫu khuôn mặt |
| Báo cáo | Xuất bảng điểm danh ra Excel |

## 4. Công nghệ sử dụng

| Lớp | Công nghệ |
| :-- | :-- |
| Backend | Python 3.11, FastAPI, Uvicorn, Pydantic v2 |
| Cơ sở dữ liệu | SQLAlchemy 2.x + **SQLite** (có thể chuyển sang PostgreSQL), 13 bảng |
| AI | ONNX Runtime (CPU); **InsightFace** gói `buffalo_s`: **SCRFD** `det_500m` (phát hiện mặt + 5 điểm mốc) và **ArcFace** `w600k_mbf` (vector 512 chiều); **MiniFASNet** (chống giả mạo); bộ theo dõi kiểu ByteTrack |
| Xử lý ảnh | OpenCV, NumPy |
| Bảo mật | PyJWT, argon2-cffi, cryptography (AES-256-GCM) |
| Báo cáo | openpyxl |
| Frontend | React, TypeScript, Vite, HTML5 Canvas |
| Kiểm thử | pytest |

## 5. Kiến trúc và cách hoạt động

Toàn bộ backend chạy trong **một tiến trình Python** (một worker Uvicorn) gồm nhiều luồng:

- **Luồng camera** luôn ghi đè vào một ô duy nhất (`LatestFrame`) nên AI chậm cũng không gây trễ tích lũy.
- **Luồng hiển thị** phát video MJPEG độc lập với luồng AI nên video luôn mượt.
- **Luồng AI** (`AIWorker`) phát hiện thưa mỗi 400 ms, theo dõi 10 Hz, gửi khung/tên/cảnh báo qua WebSocket `/ws/live` với tọa độ chuẩn hóa 0–1.

Quy trình nhận diện một khuôn mặt: **phát hiện (SCRFD) → theo dõi (track_id) → lọc chất lượng → chống giả mạo → trích vector (ArcFace) → so khớp cosine → bỏ phiếu → ghi khoảng hiện diện**.

Một khuôn mặt được xem là khớp khi **cosine ≥ 0,45**, chênh lệch với ứng viên thứ hai **≥ 0,05**, và được xác nhận qua bỏ phiếu 3/5 khung. Các ngưỡng này cấu hình được.

### Cấu trúc mã nguồn

```
backend/
├── app/
│   ├── main.py          # khởi tạo FastAPI, nạp mô hình, AIWorker, WebSocket
│   ├── config.py        # đọc .env và config.yaml
│   ├── api/             # routes.py (REST), deps.py (xác thực)
│   ├── core/            # security.py (JWT, Argon2, AES-GCM)
│   ├── db/              # models.py (13 bảng), session.py
│   ├── services/        # snapshot_store.py, excel_export.py
│   ├── realtime/        # mjpeg.py
│   └── ai/              # camera, detector_recognizer, quality, tracker,
│                        # antispoof, matcher, presence_engine, worker
├── scripts/             # seed.py, download_models.py, probe_cameras.py
├── tests/               # kiểm thử tự động
├── config.yaml
├── .env.example
└── requirements.txt
frontend/                # React + TypeScript + Vite
```

## 6. Cài đặt và chạy

**Yêu cầu:** Windows 11, Python 3.11, Node.js (bản LTS), webcam hoặc camera tương thích. Đặt dự án ở đường dẫn ngắn, không dấu (ví dụ `C:\attendance`).

**Cài đặt lần đầu** (cần Internet để tải mô hình InsightFace, khoảng 120 MB):

```powershell
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

Script tạo môi trường ảo Python, cài thư viện, tạo `.env`, tải mô hình, tạo dữ liệu mẫu và chạy `npm install`.

> Mô hình chống giả mạo `minifasnet_v2.onnx` **không được tải tự động**. Cần đặt vào `backend/models/` nếu muốn bật kiểm tra liveness.

**Chạy hệ thống** (mở hai terminal riêng):

```powershell
# Terminal 1 - backend (http://127.0.0.1:8000, tài liệu API tại /docs)
powershell -ExecutionPolicy Bypass -File .\run_backend.ps1

# Terminal 2 - giao diện (http://localhost:5173)
powershell -ExecutionPolicy Bypass -File .\run_frontend.ps1
```

Tài khoản mẫu do script seed tạo (`giangvien` và `admin`). **Phải đổi mật khẩu và các khóa `JWT_SECRET`, `EMBEDDING_KEY` trong `.env` trước khi dùng thật.**

**Chạy kiểm thử:**

```bash
cd backend
python -m pytest -q
```

## 7. Quy trình sử dụng

1. Đăng nhập, vào **Lớp học**, tạo lớp và các buổi học.
2. Vào **Sinh viên**, thêm sinh viên và ghi danh vào lớp.
3. Vào **Quét khuôn mặt**, bấm quét khi sinh viên ngồi trước camera, tích chọn từng khuôn mặt, chọn sinh viên rồi lưu.
4. Vào **Điểm danh**, chọn lớp và buổi, bấm **Bắt đầu** để nạp thư viện khuôn mặt và bắt đầu nhận diện.
5. Theo dõi video và bảng điểm danh; sửa tay khi cần.
6. Cuối buổi bấm **Chốt buổi học**, sau đó **Xuất Excel**.

**Sự cố thường gặp:** khung video đen (kiểm tra nắp webcam, chạy `python scripts/probe_cameras.py`); không gọi được tên (chắc chắn đã bấm *Bắt đầu*, sinh viên đã có mẫu và thuộc lớp đang chọn, ngồi thẳng, đủ sáng, cách camera khoảng 1 m); lỗi thư viện khi cài (dùng đúng Python 3.11 và giữ `numpy<2`).

## 8. Hạn chế đã biết

- Một camera khó nhận diện đáng tin cậy toàn bộ lớp đông ở hàng xa (mặt quá nhỏ); khi đó giảng viên sửa tay.
- Chống giả mạo chỉ **giảm thiểu**, có thể bị qua mặt bởi ảnh in chất lượng cao, màn hình độ phân giải cao hoặc mặt nạ.
- Kiểm soát truy cập chưa hoàn chỉnh: chưa giới hạn API theo vai trò, WebSocket `/ws/live` chưa xác thực.
- Chưa có tác vụ tự động dọn ảnh bằng chứng và nhật ký hết hạn.
- Chưa kiểm chứng ở quy mô lớp 40 người và với camera điện thoại; số liệu độ chính xác/hiệu năng cần bổ sung khi có điều kiện thử.
- Các mô hình InsightFace chỉ được cấp phép cho **mục đích phi thương mại**. Cần đối chiếu Nghị định 13/2023/NĐ-CP trước khi dùng dữ liệu sinh trắc thật.

## 9. Hướng phát triển

- Phân quyền theo vai trò và theo lớp; xác thực WebSocket; token video ngắn hạn.
- Đo và hiệu chỉnh ngưỡng bằng dữ liệu thật; bổ sung kiểm thử cho presence engine.
- Tự tải mô hình chống giả mạo, thêm kiểm tra chuyển động; hiển thị lý do khi chưa nhận diện.
- Hỗ trợ nhiều camera cho một lớp; chuyển sang PostgreSQL và Faiss/pgvector; tăng tốc bằng GPU.

## 10. Tài liệu

- 📄 [Báo cáo đầy đủ (Word)](docs/Bao-cao-he-thong-diem-danh.docx): phân tích, thiết kế, hiện thực, kiểm thử.
- 📄 [Phân tích thiết kế hệ thống (PDF)](Phân%20tích%20thiết%20kế%20hệ%20thống.pdf)
