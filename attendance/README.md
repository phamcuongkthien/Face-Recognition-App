# Điểm danh lớp học thông minh

## Yêu cầu
- Windows 10/11, Python 3.11 (lệnh `py -3.11`), Node.js 18+, webcam, Internet khi cài lần đầu

## Cài đặt (1 lần)
    powershell -ExecutionPolicy Bypass -File .\setup.ps1

## Chạy (mở 2 cửa sổ PowerShell)
    .\run_backend.ps1
    .\run_frontend.ps1
Mở http://localhost:5173 - đăng nhập `giangvien` / `123456` (hoặc `admin` / `admin123`).

## Quy trình sử dụng
1. Tab «Quét khuôn mặt»: chụp ảnh, gán từng khuôn mặt cho sinh viên có sẵn hoặc tạo sinh viên mới.
2. Tab «Sinh viên»: thêm / sửa / xóa sinh viên, xem và xóa mẫu khuôn mặt, quét thêm.
3. Tab «Lớp học»: tạo / sửa / xóa lớp, tích chọn sinh viên đã lưu để thêm vào lớp, tạo / sửa / xóa buổi học.
4. Tab «Điểm danh»: chọn lớp và buổi → «Bắt đầu điểm danh» → «Chốt buổi học» → «Xuất Excel».
   Lớp phải có sinh viên đã lưu khuôn mặt thì mới bắt đầu điểm danh được.

## Lệnh khác (trong thư mục backend, đã kích hoạt venv)
    python scripts/probe_cameras.py   # thử camera
    python -m pytest -q               # chạy test
