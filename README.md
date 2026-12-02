# Lattice Deduction Transformers — Sudoku Benchmark & Demo

Repo đồ án tái lập **Lattice Deduction Transformers (LDT)** và so sánh với **TRM** / **HRM** trên bài toán Sudoku, đi kèm giao diện demo bằng Gradio.

Nội dung chính:
- **Demo Gradio** (`gradio_demo/`): giải trực tiếp Sudoku 9×9 (LDT, HRM, TRM) và Snowflake Sudoku (LDT).
- **Tái lập LDT**: Sudoku-Extreme và Snowflake Sudoku (dựa trên mã gốc giấy phép MIT, xem [`LICENSE`](LICENSE)).
- **Benchmark Scaled Sudoku**: 102.456 puzzle 9×9 (chia theo ancestor, không leak) để so sánh LDT, TRM và HRM ở cùng ngân sách ~2,05M examples.

---

## Chạy demo

### 1. Cài đặt

Yêu cầu Python 3.10+:

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install torch gradio numpy
```

*(Nếu dùng GPU NVIDIA, cài bản `torch` CUDA tương ứng. App tự dùng CUDA nếu có, không thì chạy CPU.)*

### 2. Chuẩn bị checkpoint

Các file `.pt` không được commit lên Git. Đặt 4 file sau vào thư mục `checkpoints/`:

| Model | File | Bài toán |
| --- | --- | --- |
| LDT | `checkpoints/ldt_scaled_sudoku.pt` | Sudoku 9×9 |
| HRM | `checkpoints/hrm_scaled_sudoku.pt` | Sudoku 9×9 |
| TRM | `checkpoints/trm_sudoku_extreme.pt` | Sudoku 9×9 |
| Snowflake (LDT) | `checkpoints/snowflake_sudoku.pt` | Snowflake 6 chữ số |

Hoặc chạy script tải (nếu môi trường đã cấu hình nguồn):

```bash
python -m gradio_demo.fetch_checkpoints --all
```

### 3. Khởi chạy

```bash
python gradio_demo/app.py
```

Sau đó mở trình duyệt tại `http://127.0.0.1:7860`.

Tuỳ chọn dòng lệnh thường dùng:
```bash
python gradio_demo/app.py --model hrm --device cuda --port 8080 --share
```
(`--model`: `ldt` | `hrm` | `trm`, `--checkpoint`: đường dẫn `.pt` khác, `--device`: `auto` | `cuda` | `cpu`).

**Lưu ý trên Windows:** có thể chạy nhanh bằng `gradio_demo\run_demo.bat`. Nếu Windows bật Smart App Control và báo lỗi `WinError 4551` khi load DLL của `torch`/`ujson`, script sẽ tự chuyển sang WSL — hoặc chạy thẳng `gradio_demo\run_demo_wsl.bat`.

---

## Kết quả thực nghiệm

Đo trên GPU B200 (bf16, seed 0). Chi tiết tham số huấn luyện nằm trong các script ở `experiments/`.

### Tổng hợp

| Benchmark | Model | Kết quả (Test) | Ghi chú |
| --- | --- | --- | --- |
| Sudoku-Extreme (4.000 câu) | LDT | **3.995 / 4.000** (99,88%) | 0 sai, 5 timeout; train 4k steps × 512 |
| Snowflake Sudoku (1.000 câu) | LDT | **1.000 / 1.000** (100%) | 0 sai, 0 timeout; train 1k steps × 512 |
| Scaled Sudoku (10.239 câu) | LDT | **99,94%** (10.233 / 10.239) | Base: 996/1.000 · Variant: 9.237/9.239 |
| Scaled Sudoku (10.239 câu) | HRM | **34,50%** (3.532 / 10.239) | Base: 6/1.000 · Variant: 3.526/9.239 |
| Scaled Sudoku (10.239 câu) | TRM | **30,45%** (3.118 / 10.239) | Base: 0/1.000 · Variant: 3.118/9.239 |
| Killer Sudoku (144 câu) | LDT | **0 / 144** (val) | Cả zero-shot lẫn fine-tune đều chưa giải được |

### Nhận xét & giới hạn

- **Dataset Scaled Sudoku** (102.456 câu 9×9 = 10.000 base minimal + 92.456 variant): chia 8.000 / 1.000 / 1.000 theo ancestor group (seed 42), đã kiểm tra không trùng lặp và `leakage = 0`.
- **Chênh lệch trên câu khó**: trên nhóm `Val` (dễ) và puzzle nhiều gợi ý (>30 clues), TRM/HRM giải khá tốt (61–68% trên `Val`), nhưng sụp xuống dưới 3% khi cần lan truyền nhiều tầng (`ValBS`) và gần như 0% trên 1.000 câu gốc minimal. LDT giữ ~100% ở mọi mức độ khó.
- **Tài nguyên & tốc độ (Scaled Sudoku, B200)**: LDT 0,8M tham số (train+eval 1.278 s, 26,3 GB VRAM); TRM 5,0M (603 s, 31,9 GB); HRM 27,3M (368 s, 11,6 GB).
- **Killer Sudoku**: chỉ đưa thêm thông tin lồng/tổng vào input là chưa đủ; cần bổ sung thành phần kiến trúc xử lý ràng buộc tổng.
- **Lưu ý khi so sánh**: thí nghiệm chỉ chạy 1 seed, khớp ngân sách theo số examples (~2,05M) chứ không theo FLOPs; tại điểm 2.667 bước, TRM/HRM chưa hội tụ hoàn toàn và LDT có sử dụng vòng lặp solver DPLL ở test-time.

---

## Cấu trúc thư mục

```text
src/lattice_diffusion/   Kiến trúc LDT (PowersetModel, Transformer2D), data loader, utils
experiments/             Script train & eval: sudoku, snowflake, killer, scaled, scaled_trm, scaled_hrm, oneoff
upstream/                Mã gốc TinyRecursiveModels (TRM) và HRM
gradio_demo/             Giao diện web Gradio (Sudoku 9×9 và Snowflake)
```

*(Các thư mục dữ liệu/trọng số lớn như `checkpoints/`, `logs/`, `scaled-sudoku-instances/`, `scaled_sudoku_split.jsonl` nằm trong `.gitignore`.)*

Các script trong `experiments/` viết cho GPU rời (CUDA); khi chạy cần đặt `PYTHONPATH=src` và xem docstring đầu file để biết tham số.

---

## Ghi công

- **LDT**: Liam Davis, Leopold Haller, Alberto Alfarano, Mark Santolucito — [arXiv:2605.08605](https://arxiv.org/abs/2605.08605) (MIT).
- **TRM**: `upstream/TinyRecursiveModels/` (commit `c01103738605`).
- **HRM**: `upstream/HRM/` (commit `ac15626f8db0`).
