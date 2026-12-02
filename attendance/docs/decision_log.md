# Nhat ky quyet dinh
- Do an tot nghiep, phi thuong mai. May: i5 gen10, UHD 620, CPU only, Windows 11.
- Phuong an A: 1 camera truoc lop, chia vung tin cay theo kich thuoc mat (>=80px day du, 45-80 khong liveness, <45 khong du do phan giai).
- SCRFD + w600k_mbf (InsightFace), ByteTrack, MiniFASNet, cosine numpy.
- MJPEG + WebSocket metadata, box toa do chuan hoa 0-1.
- Hieu nang thuc te: detect 2-3 Hz, tracking 8-10 Hz, presence 1 Hz, demo 1 lop.
- Giai doan dev dung webcam laptop (index 0, 720p). IP Webcam dien thoai hoan lai (preview den).
- Duong dan dat o C:\attendance vi o G: co dau hieu lech file.

## Cap nhat 19/11/2026 - Sua khung "dap tim" va giao dien
- Nguyen nhan: tracker cu gan thang ket qua detect (nhieu moi lan) va cong van toc vao TUNG GOC khung
  nen khung phong to/thu nho theo nhip detect. Mo phong: dien tich dao dong ~51% (cu) -> ~1.6% (moi).
- Sua: backend/app/ai/tracker.py lam muot theo (tam, rong, cao), co vung chet, khong ngoai suy van toc;
  worker chi hien khung khi track on dinh >= 2 lan detect; giu track lau hon (max_missed 30).
- Frontend: VideoOverlay noi suy 60 FPS tu nhip 10 Hz cua may chu; khung 4 goc; giao dien sang moi.
