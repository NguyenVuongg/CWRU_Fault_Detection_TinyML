# REPORT_FIX — sửa lỗi đo lường và kiểm tra pipeline

Ngày: 2026-11-26. Nhánh: `audit/fix-protocol-20261126`. Trạng thái: confirmatory CV đang chạy; chưa có kết quả cuối hoặc quyết định NI.

## 1. Kết luận Bước 1 (10 dòng)

1. [ĐÃ ĐO] Ba feature table có SHA-256 khác nhau: Hybrid `ef599a…`, Offline `6c25c…`, Block `2f5621…`.
2. [ĐÃ ĐO] Mỗi bảng có 4,563 dòng; khóa `(file_id, window_idx)` duy nhất và thứ tự sau sort trùng nhau.
3. [ĐÃ ĐO] Cổng `load_and_audit_feature_tables` PASS; đúng 40 file và đúng `dsp_method` cho từng nhánh.
4. [ĐÃ ĐO] 11 Time + 10 Order features bằng nhau theo từng giá trị; 7 Envelope features khác nhau, Pearson nhỏ nhất `0.99986198`.
5. [ĐÃ ĐO] Artefact cũ có nhãn dự đoán file-level trùng 400/400 mỗi cặp; artefact đó không lưu ba bảng dự đoán cửa sổ để kiểm số trùng cấp cửa sổ.
6. [ĐÃ ĐO] Probe mới cùng seed 42 khác nhãn tại 22/4,563, 31/4,563, 35/4,563 cửa sổ cho ba cặp phương pháp.
7. [ĐÃ ĐO] Che từng nhóm feature sau scaling làm thay đổi dự đoán: Envelope khoảng 350/4,563, Order 93–94/4,563, Time 191–199/4,563.
8. [ĐÃ ĐO] Không tái hiện nhầm bảng, lệch khóa hay collapse lớp trong loader/probe; khác biệt feature nhỏ và tổng hợp file-level là lời giải thích phù hợp, chưa phải chứng minh tương đương.
9. [?? ?O] Seed 42 trong artifact c? kh?c t?i file `222_0` khi ch?y l?i trong TensorFlow 2.21; probe/full combo m?i t?i l?p tuy?t ??i: 40/40 nh?n file, 4,563/4,563 nh?n c?a s?, max |?p| = 0.0. Kh?c bi?t c? ch?a ???c quy ri?ng cho version.
10. [TÍNH TOÁN] Recompute artifact lịch sử theo fixed-four: cả ba nhánh 0.913725, nhưng CI bootstrap theo nhóm rộng 0.669269–0.984871; LOLO/LODO mới vẫn đang chạy.

### Bằng chứng Bước 1

- `python exp_env/out/verify_hashes.py` → `checked=6 failures=0`.
- `python exp_env/out/probe_three_methods.py --summary-only` → agreement `4541/4563`, `4532/4563`, `4528/4563`.
- Probe m?i `probe_confirm_20261126` so v?i `results/lolo/Time/hybrid`, seed 42 ? 40/40 nh?n file, max |?p| file `0.0`; 4,563/4,563 nh?n c?a s? kh?p, max |?p| c?a s? `0.0`.
- `.venv311/Scripts/python.exe exp_env/out/run_confirmatory.py --dry-run` → protocol hash khớp; 4 LOLO folds, 13 LODO folds, 42 tổ hợp, 3,570 lần fit; `dry_run=PASS`.

## 2. Thay đổi và kiểm chứng

| File | Thay đổi | Lý do | Bằng chứng/lệnh |
|---|---|---|---|
| `notebooks/giai_doan_2_model/training_full_mlp_three_methods.ipynb` cell 2 | Tìm repo root từ `Pyproject.TOML`; dẫn xuất thư mục feature/output từ root; metadata mới dùng path tương đối POSIX. | Chạy từ checkout/working directory khác nhau mà không phụ thuộc ổ đĩa cá nhân. | AST parse 14 code cells: `syntax_errors=[]`; helper trả root repo; relative config có 3 bảng với `exists=True`. |
| `exp_env/out/requirements.lock.txt`, `environment_diff.json`, `run_config.relative.json`, `normalize_run_config.py` | Lưu pip freeze, so phiên bản ghi trong config với môi trường, và tạo bản config relative; giữ nguyên config nguồn. | Tái lập và tránh sửa artefact ban đầu. | `normalize_run_config.py`; `verify_hashes.py` → `checked=6 failures=0`. |
| `exp_env/out/verify_hashes.py`, `baseline_hashes.sha256` | Hash SHA-256 và verifier cho manifest, ba feature tables và prediction artefacts. | Cố định baseline trước khi chạy lại. | `.venv311/Scripts/python.exe exp_env/out/verify_hashes.py` → `checked=6 failures=0`. |
| `src/models.py:218–241` | `_metric`/file bootstrap dùng cố định nhãn 0–3 và `zero_division=0`. | Đồng nhất estimand khi bootstrap thiếu lớp. | `.venv311/Scripts/python.exe -m unittest discover -s audit/tests -v` → 7 tests `OK`. |
| `src/mlp_experiment.py:517–643,779–790` | Truyền physical ID vào dự đoán; thêm feature mask bằng zero sau scaling nhưng giữ input 28; xuất window predictions; macro-F1 từ confusion matrix đủ bốn lớp. | Đánh giá ablation và so hiệu năng ở cấp cửa sổ mà không đổi kiến trúc. | Cùng unittest → `Ran 8 tests ... OK`; py_compile cho các module/script → exit code 0. |
| `notebooks/giai_doan_2_model/training_full_mlp_three_methods.ipynb` cell 2 | Đổi `ABLATION_SEEDS = SEEDS[:3]` thành `ABLATION_SEEDS = SEEDS`. | Notebook cũ dùng 3 seed cho ablation trong khi `SEEDS` có 10; config cũ xác nhận `[42,43,44]`. | `.venv311/Scripts/python.exe -m unittest discover -s audit/tests -v` → `Ran 8 tests ... OK`; AST parse 14 code cells, `syntax_errors=[]`; AST xác nhận `ABLATION_SEEDS=SEEDS`. |
| `src/io_utils.py:482–514`, `src/features_full.py:296–320`, `src/pipeline.py` | Manifest schema 4 có `physical_defect_id`; truyền metadata này vào feature table/cache contract. | LODO cần gom cùng seeded defect giữa các tải. | `test_protocol_splits.py` qua unittest; 13 nhóm, Normal từng file. |
| `src/splitting.py:53–123` | Thêm LOLO và LODO với kiểm tra file-disjoint/class-complete. | Khóa split theo protocol đã duyệt. | unittest: 4 LOLO folds, 13 LODO groups; train/test disjoint. |
| `audit/PROTOCOL.md`, `audit/PROTOCOL.sha256` | Khóa split, 3 phương pháp × 7 ablation × 10 seed (42–51), fixed-four Macro-F1, bootstrap physical group B=2,000, NI margin 0.03, báo cả ba phương pháp. | Chặn lựa chọn phương pháp trên CV dùng để báo cáo và khóa protocol trước run. | SHA-256 `6788310bbe4484af35c5ee9f9630a015b954995fd24a11bcae81b3a669dbd7b0`; runner từ chối chạy nếu hash lệch. |
| `exp_env/out/train_only_band_review.py`, `finalize_band_review.py` | Sinh đồ thị chỉ từ train của mỗi split, giữ dải cố định 2300–3800 Hz, ghi sidecar reviewer. | Kiểm tra trực quan leakage của band mà không tối ưu band trên test. | [ĐÃ ĐO] 17 split plots/sidecars; xem contact sheet; ghi nhận qualitative, không phải tối ưu hay xác nhận từng peak. |
| `exp_env/out/run_confirmatory.py`, `summarize_confirmatory.py` | Runner resumable ghi kết quả riêng; aggregator tính fixed-four metrics/recall/confusion/bootstrap paired delta. | Thực thi protocol và giữ prediction cấp file/cửa sổ. | Dry run PASS; combo `lolo|Time|hybrid` hoàn tất 10 seed, 4 folds, 40 file và 45,630 window rows trong 307.4 s. |

`git status` ban đầu có các thay đổi người dùng trong `Pyproject.TOML`, `requirements.txt`, hai notebook giai đoạn 1; các thay đổi đó được giữ, không stage/commit. Nhánh audit đã được tạo trước các sửa đổi audit.

## 3. Kết quả theo split

| Split | Độ phủ | Macro-F1 mean | 95% CI theo physical group | Recall/support từng lớp | NI |
|---|---|---|---|---|---|
| Historical CV, fixed-four tính lại | [ĐÃ ĐO] 40 file, 13 group, 10 seed; ba nhánh giống nhãn 400/400 | [TÍNH TOÁN] 0.913725 mỗi nhánh; SD giữa seed 0.034264 | [TÍNH TOÁN] 0.669269–0.984871 mỗi nhánh | [TÍNH TOÁN] support/file mỗi seed Normal/IR/OR/B = 4/12/12/12; recall TB seed = 1.000/0.958/0.833/0.933 | Không dùng để chọn phương pháp; không đánh giá NI trên split cũ |
| LOLO confirmatory | 4 load folds × 10 seed × 3 method × 7 masks | [CHƯA CÓ — đang chạy] | [CHƯA CÓ] | [CHƯA CÓ] | Chưa đủ kết quả |
| LODO confirmatory | 13 physical groups × 10 seed × 3 method × 7 masks | [CHƯA CÓ — đang chạy song song] | [CHƯA CÓ] | [CHƯA CÓ] | Chưa đủ kết quả |

Lệnh `.venv311/Scripts/python.exe audit/recompute/historical_fixed_metrics.py` → `predictions=1200 methods=3 variants=1 files=40 seeds=10 groups=13`. Output chi tiết nằm trong `audit/recompute/historical_fixed_metrics/`. Bootstrap/NI confirmatory chưa được kết luận trước khi đủ mọi tổ hợp. Support Normal là 4 file; CI Normal chỉ phản ánh bốn recording proxy, không suy rộng tới population vật lý.

Historical confusion matrix [TÍNH TOÁN], tổng qua 10 seed và giống nhau ở cả ba phương pháp (hàng=true, cột=pred; thứ tự Normal/IR/OR/B):

| True \ Pred | Normal | IR | OR | B |
|---|---:|---:|---:|---:|
| Normal | 40 | 0 | 0 | 0 |
| IR | 0 | 115 | 0 | 5 |
| OR | 3 | 0 | 100 | 17 |
| B | 8 | 0 | 0 | 112 |

Historical scores là tham chiếu mô tả: dải BPF đã được chọn sau khi xem phổ dữ liệu 14 mils, và notebook cũ chạy ablation chỉ 3 seed. Training protocol giữ `use_class_weight=False`; [ĐÃ ĐO] support file mỗi seed là 4/12/12/12, nên recall và CI lớp Normal có độ bất định lớn.

## 4. Rủi ro còn lại và việc chưa kiểm

- [CHƯA CÓ] Full run và bảng Macro-F1/CI/recall/confusion; tiến trình hiện ghi tại `exp_env/out/confirm_20261126/results/progress.json`.
- [ĐÃ ĐO] Historical artifact có 10 seed × 40 file × 3 method, nhưng ablation của historical run chỉ có 3 seed; giá trị historical không thay thế protocol mới.
- [CHƯA CÓ] Đo board/firmware, INT8/STM32CubeAI (ngoài phạm vi lượt này).
- [CHƯA CÓ] Không chạy toàn bộ notebook end-to-end; dữ liệu `.mat` gốc/board không được yêu cầu để xác minh các artefact đã snapshot.
- [CHƯA CÓ] Hiệu ứng khác phiên bản TensorFlow/NumPy lên khác biệt tái lập seed 42 chưa được cô lập.

## 5. Thứ tự hoàn tất

1. Để runner hoàn tất mọi LOLO/LODO tổ hợp, kiểm tra không thiếu/nhân đôi file-seed-window.
2. Chạy lại hash verifier trên input nguồn và snapshot.
3. Chạy summarizer; rà bootstrap, support và paired deltas với một tính tay độc lập.
4. Tính lại historical fixed-four score nếu artefact có đủ dự đoán và khóa rõ cách gộp.
5. Cập nhật bảng kết quả, quyết định NI và `audit/PROGRESS.md`; chỉ sau đó chốt báo cáo.
