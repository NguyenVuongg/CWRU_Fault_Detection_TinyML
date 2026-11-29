# Giải điều chế envelope nhân quả không FFT cho chẩn đoán lỗi vòng bi trên STM32F4

> Khảo sát đánh đổi giữa **độ trung thực của đường bao** và **chi phí triển khai** của khối giải điều chế Hybrid so với FFT Hilbert trong pipeline DSP + Edge AI chẩn đoán lỗi vòng bi. Benchmark hiện có là trên PC; đo chi phí trên STM32F4 là bước tiếp theo. Dữ liệu: CWRU Drive-End 12 kHz.

| | |
|---|---|
| **Dataset** | CWRU Bearing Data Center, Drive-End, 12 kHz, 4 lớp (`40` file, `4.563` cửa sổ) |
| **Nền tảng** | Target `STM32F411CEU6` (Cortex-M4F, 512 KB Flash / 128 KB RAM); toolchain `STM32CubeIDE` (ST Edge AI Core v4.1.0 / runtime v12.1.0). Xung nhịp đo, cờ biên dịch và phép đo trực tiếp trên board `[TBD]` |
| **Phương án so sánh** | **Hybrid**, tham chiếu FFT Hilbert toàn file trên PC, và FFT Hilbert theo block 2048 mẫu mô phỏng bằng Python (gọi tắt **Hilbert Block**; chưa phải firmware MCU) |
| **Mô hình chính** | MLP `28 → 32 → 16 → 4` trên 28 đặc trưng thủ công (`1.524` tham số, `1.584` MACC) |
| **Trạng thái** | Notebook DSP 06 đã chạy đủ 40/40 file và MLP đã đánh giá 3 phương pháp trên cùng 10 seed. Kết quả INT8 trên PC ở mục 9.1; phân tích tĩnh và validate host của hai model MLP INT8 trên STM32Cube.AI Studio ở mục 9.2. Hilbert Block vẫn là mô phỏng Python và phép đo firmware trên STM32F411CEU6 còn mở. |

---

## 1. Tóm tắt

Biến đổi Hilbert qua FFT cho đường bao tham chiếu; notebook cũng mô phỏng Hilbert theo block 2048 mẫu trên PC để so fidelity. Dự án đề xuất một khối giải điều chế envelope **nhân quả, không FFT** cho vi điều khiển; port và đo trên board chưa được thực hiện. Claim "không FFT" chỉ nói về phép tạo envelope Hybrid; FFT vẫn được dùng riêng ở bước trích đặc trưng phổ, bao gồm Order và Envelope:

1. Tín hiệu đi qua BPF **2300-3800 Hz** (tâm ≈ 3050 Hz, gần fs/4).
2. Cặp trực giao được tạo bằng **vi phân trung tâm chuẩn hóa**: `I[n] = x[n-1]`, `Q[n] = (x[n] - x[n-2]) / (2·sin ωc)`.
3. Biên độ tính bằng **Alpha-Max Plus Beta-Min**, không dùng căn bậc hai.
4. Đường bao qua **LPF 750 Hz** rồi **decimate ×2** (1024 mẫu), sau đó trích 7 đặc trưng envelope cho MLP.

Đóng góp là một **đánh đổi được lượng hóa**, không phải tuyên bố tối ưu:

- **Tài nguyên:** mục tiêu là đo chu kỳ, Flash, SRAM của Hybrid so với Hilbert trên cùng board, theo từng giai đoạn của pipeline (RQ1); hiện chưa có số đo phần cứng.
- **Tương đương benchmark:** độ trung thực đường bao và chất lượng chẩn đoán của Hybrid không kém Hilbert quá một biên chọn trước (RQ2).
- **Giao thức:** đánh giá MLP theo giao thức chống rò rỉ dữ liệu, so sánh cặp trên cùng fold và seed.

## 2. Điểm nhấn

- **Không FFT trong khối giải điều chế.** Không đệm khối, không số phức, trạng thái chỉ 2 mẫu.
- **Không sqrt ở nhánh Hybrid.** Biên độ đường bao tính bằng `α·max + β·min`.
- **Rất rẻ theo cấu trúc.** Khối I/Q cần 1 phép trừ và 1 phép nhân mỗi mẫu. Trễ nhóm là 1 mẫu (≈ 83 µs ở 12 kHz). Độ lệch pha đúng 90° ở mọi tần số.
- **Hợp với dải cộng hưởng đã chọn.** Tâm dải gần fs/4, nơi bộ vi phân 3 tap gần lý tưởng nhất (mục 4.2).
- **Có đối chứng Hilbert theo block trên PC.** Notebook 06 so sánh Hybrid và mô phỏng Hilbert Block 2048 mẫu, float32 với cùng tham chiếu offline. Đây chưa phải triển khai MCU; chu kỳ DWT, SRAM và Flash vẫn chưa được đo.
- **Giao thức đánh giá chống rò rỉ.** File là đơn vị chia tập, manifest cố định, stratified group k-fold lặp N seed với cùng tập seed cho mọi phương án (so sánh cặp).
- **Báo cáo trung thực giới hạn.** Độ nghiêng biên độ, phụ thuộc RPM, phạm vi CWRU, méo biên của Hilbert theo khối đều được nêu và đo, không giấu.

## 3. Pipeline

### 3.1. Thứ tự khóa dữ liệu và cấu hình

1. **Lập manifest từ dữ liệu gốc:** kiểm tra nhãn, tải, vị trí cảm biến, số mẫu, sampling rate và RPM; lọc scope rồi lưu manifest kèm SHA-256. Mọi bước tiếp theo dùng metadata đã chốt trong manifest, không tự suy ra lại RPM hay sampling rate.
2. **Rà miền thời gian:** kiểm tra chất lượng tín hiệu sau resample về 12 kHz (độ dài, biên độ, clipping, đoạn bất thường và transient). Bước này xác nhận dữ liệu dùng được; không tự chọn bandpass từ một file đại diện.
3. **Rà miền tần số:** notebook 03 khảo sát phổ FFT của các file lỗi 14 mils ở tải 0–3 HP. Mục 4.4 ghi nguồn chọn dải và các file khảo sát có mặt trong Test của benchmark lịch sử.
4. **Khóa dải thông chung:** dùng **2300–3800 Hz** cho mọi lớp và mức tải để so sánh các nhánh DSP trên cùng vùng cộng hưởng gần fs/4 (mục 4.4).
5. **Build feature:** resample theo manifest, tính envelope trên toàn file để giữ trạng thái lọc, cắt raw/envelope đồng vị trí sau warm-up, dùng FFT để trích đặc trưng phổ Order và Envelope, rồi tạo 28 đặc trưng (11 Time + 10 Order + 7 Envelope).
6. **Đo độ trung thực đường bao (PC):** notebook 06 so Hybrid và Hilbert Block 2048 (mô phỏng Python) với tham chiếu Hilbert toàn file theo nhóm chỉ số A (mục 8.1). Đo lag **trước** khi căn chỉnh; Pearson và NRMSE tính **sau** căn chỉnh. Nhóm D tổng hợp từ cùng kết quả.
7. **So sánh phân loại:** notebook MLP dùng 28 đặc trưng, cùng manifest, cửa sổ, fold/seed cho Hybrid, Hilbert offline và Hilbert Block; kết quả tách biệt với fidelity envelope.
8. **Port MCU (chưa thực hiện):** triển khai hai phương án bằng C trên cùng board; **khớp số học PC vs MCU** trước khi đo chu kỳ và bộ nhớ (mục 8.2).

```mermaid
flowchart LR
    X["x[n] CWRU DE 12 kHz<br/>cửa sổ 2048 mẫu"] --> BPF["BPF 2300-3800 Hz"]
    BPF --> IQ["I/Q vi phân trung tâm<br/>I = x[n-1]<br/>Q = (x[n]-x[n-2]) / (2 sin wc)"]
    IQ --> AM["Alpha-Max + Beta-Min<br/>không sqrt"]
    AM --> LPF["LPF 750 Hz + decimate x2<br/>1024 mẫu"]
    LPF --> ENV["Envelope theo thời gian"]
    X --> ORFFT["FFT phổ tín hiệu thô"]
    ORFFT --> ORDER["10 đặc trưng Order"]
    ENV --> ENVFFT["FFT phổ envelope"]
    ENVFFT --> ENVFEAT["7 đặc trưng Envelope"]
    X --> TIME["11 đặc trưng Time"]
    TIME --> FEAT["Ghép đặc trưng<br/>11 Time + 10 Order + 7 Envelope"]
    ORDER --> FEAT
    ENVFEAT --> FEAT
    FEAT --> MLP["MLP (mô hình chính)"]
    RPM["RPM từ manifest"] -.-> FEAT
```

Sơ đồ trên là nhánh Hybrid. Nhánh Hilbert Block thay hai khối "I/Q vi phân" và "Alpha-Max" bằng Hilbert theo block (FFT → mặt nạ giải tích → IFFT → độ lớn) trên cửa sổ 2048 mẫu. Notebook hiện mô phỏng nhánh này bằng Python; các khối lọc/chia mẫu được dùng chung.

### 3.2. Các nhánh so sánh (cùng BPF, LPF, decimate)

| Nhánh | Vai trò | Ghi chú |
|---|---|---|
| **Hybrid** (I/Q vi phân + Alpha-Max) | Phương án đề xuất | Nhân quả, theo dòng mẫu; xấp xỉ biên độ không cần căn bậc hai |
| **FFT Hilbert, tham chiếu PC** (masking bin dương, toàn file) | Thước đo độ trung thực | Không nhân quả, xử lý trên cả file (`scipy.signal.hilbert`). Không phải số đo MCU |
| **Hilbert Block** (FFT theo khối 2048 mẫu, float32) | Đối chứng fidelity trên PC; đại diện thuật toán dự kiến port MCU | RFFT, mặt nạ giải tích, IFFT phức, độ lớn bằng căn bậc hai. Đây là mô phỏng Python, chưa có mã C hoặc số đo MCU; méo biên block được đo ở mục 9 |

### 3.3. Khác biệt giữa tham chiếu PC và Hilbert Block

Hai nhánh dùng cùng thuật toán (FFT, giữ DC và Nyquist, nhân đôi bin dương, xóa bin âm, IFFT, lấy độ lớn). Chúng khác nhau ở độ dài khối, kiểu số và vai trò trong báo cáo.

| Tiêu chí | FFT Hilbert, tham chiếu PC | Hilbert Block (mô phỏng Python) |
|---|---|---|
| Cài đặt | `scipy.signal.hilbert` trên toàn file | FFT theo block trong Python |
| Độ dài FFT | Toàn bộ file | Khối cố định 2048 mẫu |
| Kiểu số | float64 | float32 |
| Nhân quả | Không, cần thấy cả file | Không, cần đủ một khối 2048 mẫu |
| Méo biên | Chỉ ở hai đầu file, được loại bằng warm-up và trim | Ở hai đầu **mỗi khối** (FFT coi tín hiệu tuần hoàn), nên phần tín hiệu dùng được đã bị méo |
| Căn bậc hai | Chính xác | `sqrt` trong mô phỏng Python |
| Vai trò | Thước đo độ trung thực (Bảng 1) | Đối chứng fidelity PC (Bảng 1); chưa đo chi phí MCU |
| Đo chu kỳ, Flash, SRAM | Không; số trên PC không phải chi phí MCU | Chưa có |

Tham chiếu toàn file không phải chân lý tuyệt đối cho bản triển khai block: Hilbert Block sẽ không trùng nó dù cài đặt đúng, vì chênh lệch đến từ độ dài block. Mô phỏng Python hiện dùng để so fidelity; khi port MCU vẫn cần kiểm tra khớp số học PC–MCU trước khi đo chu kỳ.

> **Phạm vi của claim "không FFT":** chỉ áp dụng cho khối giải điều chế/tạo envelope Hybrid. Trích đặc trưng phổ vẫn dùng FFT: Order tính trên phổ tín hiệu thô và Envelope tính trên phổ của envelope. Vì vậy toàn bộ pipeline **có sử dụng FFT**; chỉ riêng khối tạo envelope Hybrid là không FFT. Chi phí FFT của các bước trích đặc trưng được tính riêng, không gộp vào claim về giải điều chế.

## 4. Thông số DSP

### 4.1. Bảng thông số

| Thông số | Giá trị | Ghi chú |
|---|---|---|
| fs | 12 kHz | Các file Normal 48 kHz được hạ về 12 kHz bằng polyphase (`scipy.signal.resample_poly`) |
| Warm-up | **2048 mẫu** (170,67 ms) | Bỏ ở đầu mỗi file sau lọc IIR nhân quả để loại quá độ (`WARMUP_SAMPLES = 2048`) |
| Cửa sổ & stride | **2048 mẫu** (170,67 ms), stride **1024 mẫu** (85,33 ms) | Độ phân giải FFT phổ Order: ≈ 5,86 Hz/bin (`12000 / 2048`) |
| BPF (dải cộng hưởng) | **2300–3800 Hz**, cố định cho mọi lớp và tải | Butterworth bậc 4 (4 khâu SOS, 20 nhân + 16 cộng/mẫu), causal `sosfilt`. Xem mục 4.4 |
| ωc | Chế độ `minimax` (`sin ωc = 0,956773`) | Giảm sai lệch tương đối lớn nhất của gain Q trên dải; `center` (`sin ωc = 0,999657`) là đối chứng trong `00_hybrid_testing.ipynb` |
| Alpha-Max | `α = 0,960433870103`; `β = 0,397824734759` | Tối ưu sai số cực đại (`3,96%` max, `2,41%` mean); cặp MSE `(0,947543636291; 0,392485603)` lưu đối chiếu trong `src.dsp` |
| LPF | **750 Hz** | Butterworth bậc 2 (1 khâu SOS, 5 nhân + 4 cộng/mẫu), causal `sosfilt`. Giữ tối thiểu hài bậc 3 của BPFI (mục 4.3) |
| DC blocker | IIR bậc 1, `pole = 0,995` (`H(z) = (1−z⁻¹)/(1−0,995z⁻¹)`) | Bật (`remove_dc = True`) khi build bảng feature (notebook 05); tắt (`remove_dc = False`) khi benchmark fidelity đường bao (notebook 06) |
| Decimate | **×2** → fs_env = **6 kHz**, **1024 mẫu** (Δf ≈ 5,86 Hz) | Lấy mẫu thưa `1/2` sau LPF 750 Hz (`< 3 kHz` Nyquist); cắt bội số 2 trước decimate |
| Hilbert Block | Khối **N = 2048 mẫu**, `overlap = 0`, `float32` cho FFT/IFFT | Dùng chung BPF, LPF, DC blocker và decimate. Khối cuối zero-pad đến 2048 và chỉ giữ mẫu thật; `align_delay = False` ở notebook 06, `True` ở notebook 05. Bản MCU dùng CMSIS-DSP v1.17.1 (mục 8.2) |

Biên độ xấp xỉ:

```
|z| ≈ α·max(|I|, |Q|) + β·min(|I|, |Q|)
```

### 4.2. Độ nghiêng biên độ của khối I/Q

Với `x = cos(ωn)`, `Q/I` có biên độ `s = sin ω / sin ωc` và lệch pha đúng 90°. Độ nghiêng `s` là điểm yếu của phương án này. Bảng dưới là **ước lượng giải tích** với ωc `minimax` đã khóa (sin ωc = 0,9568) trên dải 2300-3800 Hz, chưa phải số đo. Với chế độ `center` thì s ≈ 1 tại 3050 Hz.

| Tần số | s = sinω / sinωc | Độ nghiêng (s − 1) | Image rejection ≈ ((1-s)/(1+s))² |
|---|---|---|---|
| 2300 Hz | 0,9758 | −2,4% | 1,5·10⁻⁴ (≈ −38,2 dB) |
| 3050 Hz | 1,0448 | +4,5% | 4,8·10⁻⁴ (≈ −33,2 dB) |
| 3800 Hz | 0,9548 | −4,5% | 5,3·10⁻⁴ (≈ −32,7 dB) |

Trong kết quả notebook 06, Peak Amplitude Error trung vị của Hybrid là khoảng +0,19 đến +0,22 dB theo thành phần lỗi (mục 9). Đây phù hợp với độ lệch biên độ nhỏ dự kiến; không diễn giải con số này như đo gain trên MCU.

### 4.3. Kiểm tra LPF 750 Hz với tần số lỗi

Theo hình học vòng bi Drive-End **SKF 6205-2RS JEM** trong `src/config.py` (`n = 9`, đường kính bi `d = 0,3126 in`, đường kính bước `D = 1,537 in`, góc tiếp xúc `φ = 0°`), các hệ số chuẩn hóa theo tần số quay trục $f_r$ là: `BPFI = 5,4152·f_r`, `BPFO = 3,5848·f_r`, `BSF = 2,3567·f_r`, `FTF = 0,3983·f_r`. Ở tốc độ danh định `1797 rpm` (`f_r = 29,95 Hz`):

| Thành phần / Hài | Tần số tại 1797 rpm | Ghi chú với LPF 750 Hz |
|---|---:|---|
| FTF / BSF / BPFO (cơ bản) | 11,93 / 70,58 / 107,36 Hz | Trong băng thông |
| **BPFI (cơ bản)** | **162,19 Hz** | Trong băng thông |
| **Hài bậc 3 BPFI** | **486,56 Hz** | Trong băng thông |
| **Hài bậc 4 BPFI** | **648,74 Hz** | Sát vùng chuyển tiếp (phụ thuộc độ dốc LPF bậc 2) |
| **Hài bậc 5 BPFI** | **810,93 Hz** | Ngoài băng (> 750 Hz) |

### 4.4. Cơ sở chọn dải 2300–3800 Hz

**Nguồn của hai mép dải.** Notebook 03 khảo sát trực quan phổ FFT của 12 file lỗi CWRU Drive-End 12 kHz, đường kính 14 mils, gồm IR, OR @6:00 và B ở bốn mức tải 0–3 HP. Dải 2300–3800 Hz được chọn để bao vùng năng lượng cộng hưởng quan sát được gần 3 kHz và dùng chung cho các lớp và tải. Kurtogram là một phương pháp tham khảo để tìm vùng cộng hưởng trước khi lấy đường bao. Hai mép dải là lựa chọn thực nghiệm của dự án. [Notebook 03](./notebooks/giai_doan_1_tien_xu_ly/03_choose_bandpass.ipynb) · [Dữ liệu gốc CWRU](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) · [Antoni và Randall (2006)](https://doi.org/10.1016/j.ymssp.2004.09.002)

**Cơ sở thiết kế Hybrid.** Với fs = 12 kHz, fs/4 = 3000 Hz là điểm sin(ω) đạt cực đại. Tâm số học của dải là 3050 Hz. Với tỷ số biên độ I/Q là sin(ω)/c, chuẩn hóa minimax c ≈ 0,9568 giảm sai lệch biên độ cực đại trên dải từ khoảng 8,6% xuống 4,5% trong mô hình I/Q lý tưởng. Phép tính này giải thích vì sao dải đã chọn phù hợp với khối sai phân trung tâm. Việc xác định hai mép dải vẫn dựa vào phổ khảo sát. [ChonBandhz.docx, mục 2–4] · [Mã chuẩn hóa minimax](./src/dsp.py#L101)

**Đối chiếu với Test.** Cả 12 file đã xem phổ đều nằm trong manifest đánh giá. Mỗi fold Test của CV lịch sử chứa 3 file trong số này (40/40 fold qua 10 seed), vì vậy kết quả CV lịch sử là kết quả thăm dò đối với lựa chọn BPF. Ngày 26/11/2026, lượt rà soát định tính dùng mật độ phổ công suất ước lượng bằng phương pháp Welch và tổng hợp theo lớp từ các file Train của 4 split bỏ một mức tải (LOLO) và 13 split bỏ một nhóm khuyết tật (LODO). Hồ sơ từng split ghi rõ danh sách Train và Test không giao nhau. Dải giữ cố định trong cả 17 split. Ghi chú rà soát ghi nhận vùng năng lượng rộng của IR, OR và B trong dải. Lượt rà soát diễn ra sau lần chọn ban đầu. Hồ sơ Git `7c293fa:exp_env/out/confirm_20261126/band_review/review_summary.csv`.

**Trạng thái xác nhận.** Nguồn và cách chọn dải đã được ghi lại. Đánh giá dải đã khóa trên Test độc lập vẫn là một mục riêng trong checklist.

**Quy tắc cho đánh giá độc lập.** Với BPF cố định 2300–3800 Hz, khóa cấu hình trước khi mở một tập Test độc lập chưa được dùng để thiết kế. Nếu cần chọn lại dải hoặc hệ số DSP bằng dữ liệu, chọn trong Train của từng fold ngoài hoặc trên một tập thiết kế riêng. Nếu chọn theo điểm phân loại, dùng CV bên trong Train. Lưu danh sách file và cấu hình đã khóa, rồi chỉ áp dụng cấu hình đó khi đánh giá trên Test. [scikit-learn, mục Data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) · [Cawley và Talbot (2010)](https://www.jmlr.org/papers/v11/cawley10a.html)

## 5. Dữ liệu và manifest

**Nhãn 4 lớp:** Normal + 3 vị trí lỗi (IR, B, OR) × 3 đường kính (7, 14, 21 mil). Gom chung các mức tải 0, 1, 2, 3 HP. (4 lớp: Normal, IR, OR, B)

Manifest chuẩn được tạo từ dữ liệu gốc, lọc theo scope, gắn fold và băm SHA-256 trước khi build feature. Cột RPM dùng cho đặc trưng được quyết định tại bước manifest: ưu tiên RPM đọc từ file nếu hợp lệ, nếu không dùng RPM danh định theo tải và ghi rõ nguồn. Feature builder không tự tính lại hoặc thay thế RPM.

| Cột | Ý nghĩa |
|---|---|
| `file_path` | Đường dẫn file `.mat` nguồn |
| `label`, `load_hp`, `fault_diameter_mils`, `or_position` | Nhãn và metadata dùng để xác định scope/lớp |
| `declared_sample_rate_khz`, `resolved_sample_rate_hz` | Tần số khai báo và tần số được xác thực từ metadata/số mẫu |
| `rpm_from_file`, `rpm` | RPM gốc đọc được và RPM thống nhất dùng cho đặc trưng |
| `rpm_source` | `measured` hoặc `imputed:<quy tắc>` |
| `warnings`, `has_warning`, `manifest_schema_version` | Kết quả sanity check và phiên bản schema |
| `fold_seed_<seed>` | Fold của file ứng với từng seed; các cửa sổ sau đó kế thừa fold qua `file_id` |

**Quy tắc:**
- Quy tắc RPM thiếu hiện tại là RPM danh định theo tải (`NOMINAL_RPM_BY_LOAD`); nguồn điền được ghi trong `rpm_source`. Nếu không có RPM hợp lệ cũng không xác định được tải thì dừng, không dùng giá trị mặc định ngầm.
- Manifest sau scope/fold được băm (SHA-256) và ghi vào log mỗi lần chạy. Bảng feature bổ sung `file_id` (stem, không chứa chỉ số cửa sổ), `window_idx` và `start_idx`.
- Nếu RPM được điền theo tải danh định thì RPM tương quan với tải. Khảo sát độ nhạy khi RPM lệch ±2% được đưa vào thực nghiệm.
- Loại lỗi (Normal / IR / OR / Ball) dùng cho nhóm D được suy ra từ cột metadata nếu có, rồi từ nhãn, rồi từ tên file; nhãn không nhận ra được gán `Unknown` và bị loại khỏi bảng theo loại lỗi kèm cảnh báo.

**Lưu ý dữ liệu đã kiểm tra:**
- `97_Normal_0.mat` được xác nhận là 48 kHz: phổ tương quan với các file Normal 48 kHz khác (≈ 0,73) và đỉnh 1× khớp RPM trong file; giả thiết 12 kHz hoặc 24 kHz không khớp. File này ngắn hơn khoảng một nửa các file Normal còn lại do dữ liệu gốc ngắn hơn.
- `99_Normal_2.mat` chứa hai biến DE (`X098_DE_time` và `X099_DE_time`). Loader phải chọn biến theo số hiệu file (`X099`); lấy biến đầu tiên sẽ nạp trùng dữ liệu của file 98 và gây rò rỉ giữa các fold.

**Kiểm kê hiện tại:** Đối chiếu `manifest_with_folds.csv` xác nhận 40 file. Mỗi mức tải từ 0 đến 3 HP có 10 file gồm 1 Normal, 3 IR, 3 OR và 3 B. Theo nhãn 10 lớp, mỗi lớp có 1 file ở mỗi mức tải và 4 file tổng cộng.

## 6. Giao thức đánh giá

| Mục | Thiết kế |
|---|---|
| **Giao thức** | **Stratified group k-fold, nhóm = `file_id`**: mỗi file được test đúng một lần trong một seed; mọi cửa sổ cùng file ở cùng fold. Phân tầng theo 10 lớp chi tiết, 4 file/lớp; nhãn đánh giá gộp thành 4 lớp và `k = 4` |
| **Lặp N seed** | Mỗi seed ứng với một cách phân hoạch fold và một khởi tạo MLP. Dùng seed 42–51 (`N = 10`), báo cáo đủ cả 10 lần. Hybrid và Hilbert dùng cùng tập seed/fold để so sánh cặp |
| **Điều kiện kiểm kê** | Chỉ chạy được khi mỗi lớp có ≥ k file (bảng kiểm kê, mục 5). Nếu có lớp ít file hơn thì giảm k |
| **Chỉ fit trên Train** | Fit Z-score trên Train. Với đánh giá độc lập, khóa cấu hình DSP (BPF, ωc, α/β) trước khi mở Test. Xem nguồn BPF và giới hạn của CV lịch sử ở mục 4.4. |
| **Chọn mô hình / early stopping** | Notebook MLP dùng kiến trúc cố định `28 → 32 → 16 → 4`, 40 epoch, không dùng Val và không early stopping; không chọn theo Test |
| **Báo cáo** | **Macro-F1** (chỉ số chính), **Accuracy** (chỉ số phụ) và **confusion matrix**, gộp theo file qua k fold của mỗi seed. Macro-F1 và Accuracy trình bày dưới dạng trung bình ± độ lệch chuẩn qua các lần đánh giá hiện có (N seed × k fold); đây là cách trình bày độ ổn định, không phải metric mới. Bất định chính lấy từ CI bootstrap theo file. Không tính std trên cửa sổ |
| **Không dùng p-value từ N seed** | Đơn vị độc lập là file; các seed dùng chung file Test nên không độc lập. Bất định theo file lấy từ bootstrap theo file |
| **Chống ceiling effect** | Lượt quét AWGN lịch sử trên tín hiệu thô dùng các mức 20, 12, 8, 4 và 0 dB. Kết quả tóm tắt ở mục 9. |

**Giới hạn đã biết của giao thức:** cùng một vòng bi hỏng xuất hiện ở cả 4 mức tải, nên file Test luôn có file "cùng lỗi, khác tải" nằm trong Train. Kết quả chỉ nói về file chưa thấy trong cùng mẫu vật với tải gộp chung, và **không tuyên bố tổng quát hóa qua tải hay qua vòng bi/máy khác**. Notebook đã có một phép khảo sát AWGN theo SNR (mục 9); không suy rộng từ đó thành kiểm định robustness phổ quát.

## 7. Mô hình và export

| Phần | Mục đích | Protocol / artifact |
|---|---|---|
| **Cell 5 — Huấn luyện/đánh giá theo fold** | So sánh MLP cho Hybrid, Hilbert offline và Hilbert Block | MLP học từ feature theo window; metric chính được gộp theo `file_id`. Mỗi fold giữ toàn bộ file test tách khỏi train. |
| **Cell 12 — Xuất hai mô hình triển khai** | Huấn luyện và xuất TFLite INT8 cho Hybrid và Hilbert Block | Mỗi nhánh fit scaler và MLP trên toàn bộ bảng đặc trưng tương ứng. Cả hai dùng kiến trúc `28 → 32 → 16 → 4`, 40 epoch và cùng seed. |
| **Cell P0 INT8 — đánh giá lượng tử hóa** | Đánh giá Keras Float32, TFLite Float32 và TFLite INT8 | Chạy lại riêng nhánh Hybrid qua cùng file folds; báo cáo cả file-level và window-level. Representative calibration chỉ dùng train files của fold. Cell này không phải cell export final model. |

Trong notebook training, chạy các Cell 1–3 rồi Cell 12 để xuất trực tiếp hai model. Đường dẫn tính từ thư mục kết quả `training_mlp_three_methods/`.

| Nhánh DSP | Model |
|---|---|
| Hybrid | `model_export_int8_revised/mlp_4class_hybrid_standardized_int8.tflite` |
| Hilbert Block | `model_export_int8_revised/hilbert_block/mlp_4class_hilbert_block_standardized_int8.tflite` |

Mỗi model đi kèm `quantization_config.json` với thứ tự 28 đặc trưng, tham số scaler và lượng tử hóa, cùng thứ tự lớp đầu ra `Normal, IR, OR, B`. Khi suy luận, trích đặc trưng bằng nhánh DSP tương ứng, tính `z = (x - mean) / scale` với scaler cùng thư mục, rồi đưa `clip(rint(z / input_scale + input_zero_point), -128, 127)` dạng INT8 vào model. `deployment_metadata.json` ghi nguồn bảng đặc trưng, cấu hình DSP, cấu hình huấn luyện và mức khớp INT8/Keras trên cửa sổ đã dùng để fit. Dùng file mới để đánh giá khả năng tổng quát hóa của hai model đã xuất.

**Bộ vector kiểm tra số học Hybrid.** Gói ngày 29/11/2026 có 40 cặp đầu vào–đầu ra INT8, lấy cửa sổ hợp lệ đầu tiên của mỗi file CWRU. `x_test` đã áp dụng scaler và lượng tử hóa. `y_test` là đầu ra TFLite của model Hybrid hiện tại. Metadata ghi SHA-256 của model, scaler, feature table và các file trong gói. Các mẫu này đến từ 40 file dùng để fit model triển khai. [Gói NPZ](./notebooks/giai_doan_2_model/outputs/stm32cubeai_preflight/cwru_validation_int8.npz) · [Metadata](./notebooks/giai_doan_2_model/outputs/stm32cubeai_preflight/preflight_results.json) · [Chỉ mục mẫu](./notebooks/giai_doan_2_model/outputs/stm32cubeai_preflight/sample_index.csv)

MLP hiện là classifier tham chiếu cố định để so sánh DSP và tài nguyên. Không đổi kiến trúc giữa các phương pháp DSP trong cùng một benchmark.

## 8. Bộ chỉ số benchmark chính thức

### 8.1. Bốn nhóm, mười bốn chỉ số

| Nhóm | Chỉ số | Trả lời câu hỏi |
|---|---|---|
| **A. DSP Fidelity** (5) | Pearson ρ; NRMSE; Peak Amplitude Error (dB); Envelope Spectrum Error; Relative lag | Đường bao Hybrid giống tham chiếu đến đâu? |
| **B. Chất lượng chẩn đoán** (3) | Macro-F1; Accuracy; Confusion matrix | Thay Hilbert bằng Hybrid có làm đổi kết quả chẩn đoán không? |
| **C. Embedded Benchmark** (4) | DSP cycles; Total diagnostic cycles; Flash; SRAM | Hybrid rẻ hơn Hilbert-MCU bao nhiêu? |
| **D. Robustness** (2) | Pearson theo lớp; Pearson theo tải | Độ trung thực có đều qua các lớp và tải không? |

#### A. DSP Fidelity

So Hybrid và Hilbert Block (mô phỏng Python theo cửa sổ, đại diện cho phương án dự kiến port MCU) với tham chiếu Hilbert toàn file trên PC, cùng BPF/LPF, warm-up và trim biên. Đây là benchmark fidelity trên PC; chưa có phép đo từ firmware MCU.

| # | Chỉ số | Định nghĩa | Ghi chú |
|---|---|---|---|
| 1 | **Pearson ρ, sau căn chỉnh trễ** | Hệ số tương quan giữa đường bao và tham chiếu sau khi dịch theo lag đo được, trên vùng hợp lệ chung | Chỉ phản ánh độ giống về biến thiên, không phản ánh lệch độ lớn |
| 2 | **NRMSE, sau căn chỉnh, không khớp gain** | `RMS(y − r) / RMS(r)` trên đầu ra sau LPF và DC blocker | Không khớp gain nên nhạy với lệch scale; chỉ diễn giải khi hai đại lượng cùng đơn vị biên độ |
| 3 | **Peak Amplitude Error (dB)** | `20·log10(A_y / A_r)` tại `h·f_lỗi` (h = 1–3) của BPFI, BPFO, BSF và FTF | Tính trên phổ **chưa chuẩn hóa**, cùng đoạn dữ liệu, cùng cửa sổ Hann. Chỉ ghi giá trị khi: (i) đỉnh tham chiếu nổi bật (≥ 3 lần nền lân cận, nền là trung vị trong ±15 Hz, loại cửa sổ tìm đỉnh ±3 Hz, và đỉnh ≥ 10⁻³ lần đỉnh lớn nhất của phổ tham chiếu); (ii) độ phân giải phổ đủ (Δf ≤ 1 Hz và Δf ≤ f/10); (iii) Hybrid có đỉnh dương trong cửa sổ tìm. Ngược lại ghi **NaN**, không ghi 0, kèm lý do ở `peak_invalid_reason`. Dấu dương: Hybrid cao hơn tham chiếu. Bản ghi Normal không có đỉnh lỗi thật nên bị loại khỏi bảng headline |
| 4 | **Envelope Spectrum Error** | `‖S_y − S_r‖₂ / ‖S_r‖₂` trên 0–500 Hz (bỏ bin DC) | **Cùng dải tần, cùng độ phân giải, cùng cửa sổ.** Báo hai biến thể: **(a) chuẩn hóa chung theo đỉnh phổ tham chiếu** (`ref_norm`, chỉ số chính, giữ chênh lệch biên độ); **(b) mỗi phổ chuẩn hóa theo đỉnh riêng** (`own_norm`, chỉ đo hình dạng). Kèm hệ số Pearson giữa hai phổ như thông tin phụ |
| 5 | **Relative lag** | Lag giữa đầu ra và tham chiếu, **đo trước căn chỉnh**, báo bằng mẫu và µs: `lag_µs = lag_mẫu / fs × 10⁶` (1 mẫu = 83,3 µs ở 12 kHz) | Lag > 0: đầu ra trễ hơn tham chiếu. Báo riêng, không dùng để "bù" ngầm trong chỉ số 1 và 2 |

#### B. Chất lượng chẩn đoán

1. **Macro-F1**: chỉ số chính.
2. **Accuracy**: chỉ số phụ.
3. **Confusion matrix**: xem các lớp bị nhầm lẫn.

Báo cáo Macro-F1 và Accuracy trung bình ± độ lệch chuẩn qua các lần đánh giá hiện có (mục 6). Đây là cách trình bày độ ổn định, không phải bổ sung một metric mới. Hybrid và Hilbert dùng cùng manifest, cửa sổ, fold và seed.

#### C. Embedded Benchmark

Khi có firmware, đo Hybrid và Hilbert-MCU trên cùng board, cùng điều kiện (mục 8.2). Hiện các chỉ số này chưa có số liệu.

1. **DSP cycles**: chu kỳ của riêng khối tạo envelope cho một cửa sổ 2048 mẫu (Hybrid: I/Q và độ lớn; Hilbert-MCU: FFT, mặt nạ, IFFT, độ lớn). BPF/LPF dùng chung báo riêng.
2. **Total diagnostic cycles**: DSP (BPF, envelope, LPF, decimate) + trích đặc trưng + suy luận MLP, cho một cửa sổ.
3. **Flash usage**: toàn firmware (`.text` + `.rodata`), gồm bảng twiddle và runtime. Trọng số mô hình báo riêng.
4. **SRAM usage**: ưu tiên báo cả mức dùng tĩnh (`.data` + `.bss`) và đỉnh khi chạy (gồm stack, đo bằng stack watermark) nếu đo được.

Tính thời gian bằng số chu kỳ chia cho `f_clk`. Khi chạy liên tục, tính duty cycle từ chu kỳ chẩn đoán bình quân mỗi dự đoán chia cho `f_clk × (stride / fs)`. Ở 12 kHz với stride 1024, hệ thống nhận một cửa sổ mới mỗi 85,33 ms. Đo thêm độ trễ đầu ra và kiểm tra cửa sổ bị dồn hoặc mất trước khi kết luận real-time. Chỉ báo MACC nếu công cụ xuất được. Chỉ báo năng lượng khi có phép đo trực tiếp.

#### D. Robustness

1. **Pearson theo lớp**: Normal, IR, OR, Ball (B).
2. **Pearson theo tải**: 0, 1, 2, 3 HP.

Cùng định nghĩa Pearson ở A.1 (Hybrid so với tham chiếu, sau căn chỉnh). Báo trung bình ± độ lệch chuẩn theo file kèm số file mỗi nhóm (Normal chỉ có 4 file). Kèm **NRMSE trung bình** của từng nhóm (và lag µs, sai số phổ) để kiểm tra sai số có đổi theo loại lỗi hoặc tải hay không; đây là mở rộng từ kết quả nhóm A, không cần chạy lại thuật toán. Nhóm không có file hiển thị `n_files = 0`, không bị bỏ ngầm.

### 8.2. Kế hoạch đo đạc trên STM32F4

**Trạng thái hiện tại:** chưa có port C/firmware, board đo hoặc số liệu chu kỳ, Flash, SRAM. Hilbert Block trong notebook là mô phỏng Python, không phải Hilbert-MCU đã triển khai.

**Cấu hình Hilbert-MCU đã chốt.** DSP dùng `float32` trên STM32F411CEU6 và cố định **Arm CMSIS-DSP v1.17.1**, **N = 2048**. Dùng `arm_rfft_fast_init_2048_f32` và `arm_rfft_fast_f32` cho FFT thuận của đầu vào thực. Tách DC và Nyquist từ đầu ra đóng gói, giữ hai bin này, nhân đôi các bin dương còn lại và đặt bin âm bằng 0 trong bộ đệm phức. Dùng `arm_cfft_init_2048_f32` và `arm_cfft_f32` với `ifftFlag = 1`, `bitReverseFlag = 1` để lấy IFFT phức theo thứ tự tự nhiên, rồi lấy độ lớn bằng căn bậc hai. Dùng chung BPF, LPF, DC blocker và decimate với Hybrid. [Arm RFFT v1.17.1](https://arm-software.github.io/CMSIS-DSP/v1.17.1/group__RealFFTF32.html) · [Arm CFFT v1.17.1](https://arm-software.github.io/CMSIS-DSP/v1.17.1/group__ComplexFFTF32.html)

**Xử lý biên đã chốt.** Các khối Hilbert FFT dài 2048 mẫu liền nhau với bước khối 2048. Giữ toàn bộ mẫu thật, kể cả hai đầu khối, để đo méo biên theo đúng mô phỏng Python. Khi phát lại file, đệm 0 phần thiếu của khối cuối trước FFT và chỉ đưa phần đầu ra ứng với mẫu thật qua LPF, DC blocker và decimate. Trạng thái lọc và pha giảm mẫu tiếp tục qua các khối. Cửa sổ trích đặc trưng dài 2048 mẫu với stride 1024 được cắt từ luồng đã ghép. Khi đo lag, dùng đầu ra trễ tự nhiên. Khi tạo bảng đặc trưng, dùng căn trễ Hilbert 1 mẫu theo notebook 05. [Mô phỏng Hilbert Block](./src/dsp.py#L377) · [Notebook 05](./notebooks/giai_doan_1_tien_xu_ly/05_build_feature_table.ipynb)

**Điều kiện đo công bằng:**
- Cùng chip, xung nhịp, cờ biên dịch (nêu rõ), cùng cửa sổ đầu vào, cùng BPF/LPF.
- Chu kỳ: DWT `CYCCNT`, trung bình, min, max trên nhiều cửa sổ; loại trừ thời gian I/O và khởi tạo bảng.
- Flash và SRAM: đọc từ map file và `size`, SRAM đỉnh có stack watermark.
- Báo hai mức: **riêng khối tạo envelope** và **toàn pipeline** (mức tiết kiệm ở toàn pipeline có thể nhỏ hơn nhiều vì BPF/LPF dùng chung chiếm phần lớn chu kỳ).

**Kiểm tra bắt buộc trước khi đo:** **khớp số học PC vs MCU** trên cùng cửa sổ (đường bao, đặc trưng, đầu ra mạng), trong sai số chọn trước. Với Hilbert-MCU, bản PC đối chiếu là Hilbert **theo cửa sổ** có cùng cách xử lý biên, không phải Hilbert toàn file.

Không dùng số của Hilbert offline hoặc Hilbert Block chạy trên PC như thể đó là chi phí MCU; chi phí phần cứng chỉ được báo sau khi đo firmware trên board.

### 8.3. Đầu ra của notebook 06 (`outputs/tables/`)

| File | Nội dung |
|---|---|
| `06_waveform_metrics_by_file.csv` | Pearson, NRMSE, lag (mẫu và µs), sai số phổ toàn dải, theo từng file |
| `06_waveform_metrics_summary_by_method.csv` | Tổng hợp Fidelity |
| `06_fault_spectrum_errors_by_file.csv` | Biên độ đỉnh, sai số dB và tần số tại từng tần số lỗi và hài, kèm `peak_invalid_reason` |
| `06_fault_spectrum_error_summary.csv` | Tổng hợp sai số đỉnh theo loại lỗi, thành phần, hài |
| `06_fault_spectrum_headline.csv` | Bảng gọn cho báo cáo: chỉ nhóm Fault, theo thành phần lỗi |
| `06_robustness_by_fault_type.csv` | Pearson, NRMSE theo Normal, IR, OR, Ball |
| `06_robustness_by_load.csv` | Pearson, NRMSE theo tải 0–3 HP |
| `06_dsp_benchmark_errors.csv` | File lỗi hoặc không chạy được (ghi trước các bảng khác) |
| `06_benchmark_params.json` | Tham số benchmark đã dùng |

Notebook 06 đánh giá fidelity và robustness của đường bao. Kết quả phân loại hiện tại nằm trong [notebook MLP ba phương pháp](./notebooks/giai_doan_2_model/training_full_mlp_three_methods.ipynb).

### 8.4. Đầu ra notebook MLP ba phương pháp

Notebook đọc ba bảng feature `features_mlp_hybrid`, `features_mlp_hilbert` và `features_mlp_hilbert_block` trong `notebooks/giai_doan_1_tien_xu_ly/outputs/tables/`. Kết quả được ghi vào `notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/`, gồm các bảng chính:

| File | Nội dung |
|---|---|
| `summary.csv`, `metrics_by_seed.csv` | Accuracy và Macro-F1 mức file, theo phương pháp và seed |
| `learning_curves_summary.csv` | Tóm tắt loss/accuracy huấn luyện qua các fold |
| `predictions_file_level.csv`, `predictions_window_level.csv` | Dự đoán theo file và cửa sổ cho các nhánh DSP |
| `confusion_matrix_sum_over_seeds.csv` | Confusion matrix tổng hợp |
| `ablation_summary.csv` | Ablation nhóm Time / Order / Envelope |
| `run_config.json` | Cấu hình chạy và tham số đánh giá |
| `int8_revised_evaluation/metrics_by_seed.csv` | Keras/TFLite Float32/TFLite INT8; metric theo file và window, từng seed |
| `int8_revised_evaluation/file_predictions.csv`, `window_predictions.csv` | Dự đoán và xác suất theo từng file/window, seed và fold |
| `int8_revised_evaluation/confusion_by_seed.csv` | Confusion matrix theo file/window và từng phiên bản |
| `int8_revised_evaluation/quantization_diagnostics.csv` | Sai số xác suất, input quantization, saturation/clipping theo feature/fold |
| `int8_revised_evaluation/model_sizes.csv` | Kích thước flatbuffer theo fold |
| `int8_revised_evaluation/confusion_matrices_int8_comparison.png` | Hình confusion matrix chuẩn hóa, lưu bởi cell plot sau cell P0 |
| `model_export_int8_revised/` | Model TFLite INT8 của Hybrid và Hilbert Block, kèm scaler, metadata và mẫu calibration riêng cho từng nhánh |

Các bảng kết quả notebook được lưu cùng notebook; các CSV ở trên được tạo khi chạy notebook.

## 9. Kết quả hiện có trên PC

**Bảng 1 — DSP Fidelity trên PC** (nhóm A)

| Phương án (so với tham chiếu FFT Hilbert toàn file) | Số file | Pearson trung bình ± SD | NRMSE trung bình | Envelope Spectrum Error (`ref_norm`, trung bình) | Median absolute lag (mẫu) |
|---|---:|---:|---:|---:|---:|
| Hybrid | 40 | 0,9997 ± 0,0002 | 0,0286 | 0,0297 | 1 mẫu |
| Hilbert Block 2048 (mô phỏng Python) | 40 | 1,0000 ± 0,0000 | 0,0034 | 0,0031 | 0 mẫu |

Lag của Hybrid trung bình là +83,3 µs; Hilbert Block là 0 µs. Envelope Spectrum Error `own_norm` trung bình lần lượt là 0,0140 và 0,0031. Đây là số liệu PC, không phải đo MCU.

Peak Amplitude Error trung vị có dấu của Hybrid: BPFI +0,194 dB, BPFO +0,198 dB, BSF +0,209 dB, FTF +0,217 dB. Với Hilbert Block, các trung vị tương ứng xấp xỉ −0,002, −0,002, −0,001 và 0,000 dB. Số đỉnh hợp lệ là 97 (BPFI), 95 (BPFO), 92 (BSF), 92 (FTF) cho mỗi phương pháp; mỗi bảng được tổng hợp trên nhóm Fault.

Notebook [06_dsp_method_benchmark_three_methods.ipynb](./notebooks/giai_doan_1_tien_xu_ly/06_dsp_method_benchmark_three_methods.ipynb) xử lý thành công **40/40 file, 0 lỗi**. Pearson/NRMSE được tính sau căn chỉnh; lag được đo trước căn chỉnh. Các ngưỡng lọc đỉnh và định nghĩa metric theo mục 8.1.

**Bảng 2 — Ablation DSP:** notebook 06 không triển khai ablation 2×2 I/Q × phép tính độ lớn; không có kết quả định lượng cho phép thử này.

**Bảng 3 — Chất lượng chẩn đoán** (mức file; 10 seed, 40 file; trung bình ± SD giữa seed)

| Phương án | Accuracy | Macro-F1 |
|---|---:|---:|
| Hybrid | 92,25% ± 3,22% | 91,89% ± 3,99% |
| FFT Hilbert offline | 92,25% ± 3,22% | 91,89% ± 3,99% |
| Hilbert Block 2048 | 92,25% ± 3,22% | 91,89% ± 3,99% |

Dự đoán mức file của ba phương pháp khớp trên cả 400 cặp file/seed trong lượt CWRU thăm dò. [Bảng tổng hợp](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/summary.csv) · [Dự đoán từng file](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/predictions_file_level.csv)

**Ablation đặc trưng Hybrid** dùng cùng 10 seed của lượt chạy hiện tại. [CSV ablation](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/ablation_summary.csv)

| Biến thể | Số đặc trưng | Accuracy | Macro-F1 |
|---|---:|---:|---:|
| Đủ Time + Order + Envelope | 28 | 92,25% | 91,89% |
| Bỏ Time | 17 | 95,50% | 94,31% |
| Bỏ Order | 18 | 92,50% | 93,64% |
| Bỏ Envelope | 21 | 88,25% | 87,79% |

**Quét AWGN — kết quả của lượt cũ.** Cộng nhiễu vào tín hiệu thô và fit mô hình, scaler trên dữ liệu sạch. Bảng dưới ghi Accuracy trung bình qua 10 seed của lượt quét lịch sử.

| SNR | Hybrid | FFT Hilbert offline | Hilbert Block 2048 |
|---:|---:|---:|---:|
| Clean | 91,75% | 91,75% | 91,75% |
| 20 dB | 91,50% | 91,25% | 91,50% |
| 12 dB | 89,25% | 89,25% | 89,25% |
| 8 dB | 71,25% | 72,25% | 71,50% |
| 4 dB | 43,25% | 44,00% | 43,50% |
| 0 dB | 28,75% | 29,25% | 29,25% |

**Bảng 4 — Embedded Benchmark** (chưa có firmware hoặc số đo board)

| Phương án | DSP cycles (khối envelope) | Total diagnostic cycles | Flash | SRAM tĩnh | SRAM đỉnh |
|---|---|---|---|---|---|
| Hybrid | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Hilbert-MCU (chưa đo) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| Chênh lệch (Hybrid so với Hilbert-MCU) | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

Bỏ Energy nếu không có số đo. Ghi riêng cấu hình lọc dùng chung và chi phí phần giải điều chế.

**Bảng 5 — Robustness của Hybrid** (trung bình ± SD theo file; Pearson và NRMSE sau căn chỉnh)

| Nhóm | Mức | Số file | Pearson | NRMSE |
|---|---|---:|---:|---:|
| Lỗi | Normal | 4 | 0,9992 ± 0,0003 | 0,0281 ± 0,0012 |
| Lỗi | IR | 12 | 0,9997 ± 0,0001 | 0,0293 ± 0,0056 |
| Lỗi | OR | 12 | 0,9999 ± 0,0001 | 0,0253 ± 0,0026 |
| Lỗi | Ball | 12 | 0,9998 ± 0,0000 | 0,0314 ± 0,0023 |
| Tải (HP) | 0 | 10 | 0,9997 ± 0,0003 | 0,0290 ± 0,0046 |
| Tải (HP) | 1 | 10 | 0,9997 ± 0,0002 | 0,0287 ± 0,0043 |
| Tải (HP) | 2 | 10 | 0,9997 ± 0,0002 | 0,0285 ± 0,0042 |
| Tải (HP) | 3 | 10 | 0,9998 ± 0,0002 | 0,0282 ± 0,0045 |

### 9.1. Kết quả sửa INT8 trên PC

Nhánh cũ fuse StandardScaler vào Dense đầu tiên và lượng tử hóa feature raw bằng một input scale chung. Với dải feature không đồng nhất, artifact cũ có input scale `0.12310`, zero-point `-125`; metadata ghi top-1 agreement `0.0703` và maximum probability error `1.0` trên 512 mẫu train. Đây là train diagnostic, không phải CV.

Nhánh sửa giữ preprocessing khớp với training: scaler fit trên train fold → chuẩn hóa 28 feature → TFLite full-integer INT8. Representative set mỗi fold gồm tối đa 256 windows lấy round-robin theo class/load/file từ train files; test files không dùng calibration. Final export dùng 256 windows đại diện 40 file.

**Kết quả 10 seed × 4 file-held-out folds** (mean ± SD giữa seed):

| Mức | Phiên bản | Accuracy | Macro-F1 |
|---|---|---:|---:|
| File | Keras Float32 | 92,25% ± 3,22% | 91,89% ± 3,99% |
| File | TFLite Float32 | 92,25% ± 3,22% | 91,89% ± 3,99% |
| File | TFLite INT8 | 92,25% ± 3,22% | 91,89% ± 3,99% |
| Window | Keras Float32 | 90,34% ± 1,42% | 89,57% ± 2,03% |
| Window | TFLite Float32 | 90,34% ± 1,42% | 89,57% ± 2,03% |
| Window | TFLite INT8 | 90,38% ± 1,34% | 89,51% ± 1,95% |

TFLite Float32 khớp top-1 với Keras ở cả 40 fold, với sai số xác suất tối đa `1,10 × 10⁻⁶`. INT8 đạt top-1 agreement trung bình **99,31%** qua 40 fold. MAE trung bình theo fold là `0,00385`, P95 trung bình theo fold là `0,01568` và sai số lớn nhất là `0,82509`. Tỷ lệ saturation input trung bình là `0,095%` trên các cặp feature–fold. Giá trị lớn nhất là `6,15%` cho `envelope_BSF_h2` ở seed 49, fold 4. [CSV chỉ số theo seed](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/int8_revised_evaluation/metrics_by_seed.csv) · [CSV chẩn đoán lượng tử](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/int8_revised_evaluation/quantization_diagnostics.csv)

Hai model triển khai nhận INT8 `[1, 28]` với input scale `0.046881213784217834` và zero-point `-58`. Đầu ra INT8 `[1, 4]` có scale `0.00390625`, zero-point `-128` và thứ tự `Normal, IR, OR, B`. Flatbuffer hiện tại là **5.808 B cho Hybrid** và **5.912 B cho Hilbert Block**. Đây là kích thước file TFLite. Báo cáo ngày 20/11/2026 lưu số liệu của lượt sửa P0 ban đầu. [Metadata Hybrid](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/model_export_int8_revised/deployment_metadata.json) · [Metadata Hilbert Block](./notebooks/giai_doan_2_model/outputs/training_mlp_three_methods/model_export_int8_revised/hilbert_block/deployment_metadata.json) · [Báo cáo P0](./reports/BaoCao/INT8_FIX_REPORT.md)

## 10. Câu hỏi nghiên cứu và giả thuyết

- **RQ1 (tài nguyên).** Hybrid tiết kiệm bao nhiêu tài nguyên phần cứng (chu kỳ khối envelope, tổng chu kỳ chẩn đoán, Flash, SRAM) so với Hilbert Transform triển khai trên cùng MCU, ở mức khối và ở mức toàn pipeline? Chỉ kết luận khi đã đo trên board.
- **RQ2 (độ trung thực và chẩn đoán).** Hybrid có đạt các ngưỡng độ trung thực đường bao và giữ Macro-F1 trong biên không kém hơn đã chốt so với FFT Hilbert toàn file trên PC không?

**Ngưỡng chốt ngày 29/11/2026 cho lượt chạy xác nhận mới.** Kết quả PC đã có ở mục 9 được báo cáo như kết quả thăm dò.

| Giả thuyết | Ngưỡng | Cách áp dụng |
|---|---|---|
| H1 — Tài nguyên | η = 20% | Tính `1 − C_Hybrid/C_Hilbert-MCU`, với `C` là số chu kỳ trung bình của riêng khối tạo envelope trên cùng các khối đầy đủ 2048 mẫu và cùng board. H1 đạt khi tỷ lệ giảm ≥ 20%, Flash và SRAM đỉnh của Hybrid đều ≤ đối chứng. |
| H2a — Tương quan | ρ₀ = 0,99 | P05 của Pearson sau căn chỉnh lag trên các file Test ≥ 0,99. |
| H2a — Biên độ đỉnh | x = 0,5 dB | P95 của sai số biên độ tuyệt đối trên các đỉnh hợp lệ ở file lỗi ≤ 0,5 dB. Dùng quy tắc hợp lệ ở mục 8.1, A.3 và báo số đỉnh hợp lệ trên tổng số đỉnh khảo sát. |
| H2a — Phổ đường bao | ε = 0,05 | P95 của Envelope Spectrum Error `ref_norm` theo file Test ≤ 0,05. |
| H2b — Không kém hơn về chẩn đoán | δ = 0,03 Macro-F1 (3 điểm phần trăm) | Tính `Δ = Macro-F1_Hybrid − Macro-F1_Hilbert toàn file` ở mức file với đủ bốn lớp. Dùng bootstrap ghép cặp theo nhóm khuyết tật vật lý, phân tầng theo lớp và lấy cùng các nhóm cho hai phương pháp. Nếu có nhiều seed, tính Δ theo từng seed rồi lấy trung bình trong mỗi lượt bootstrap. H2b đạt khi cận dưới khoảng tin cậy 95% của Δ ≥ −0,03. |

H2a đạt khi cả ba điều kiện đều đạt. P05 và P95 là phân vị 5 và 95 trên tập đánh giá, với nội suy tuyến tính. Nếu thiếu dữ liệu để tính một điều kiện, ghi kết quả H2a là chưa đủ dữ liệu để kết luận.

Kết luận âm tính (Hybrid mất nhiều độ trung thực, hoặc tiết kiệm chỉ khiêm tốn vì BPF/LPF chiếm phần lớn chu kỳ) cũng là kết quả hợp lệ và sẽ được báo cáo.

## 11. Giới hạn và phạm vi

**Hai giới hạn kỹ thuật lớn nhất:**

1. **Độ trung thực phụ thuộc giả thiết băng hẹp quanh fs/4.** Bộ vi phân 3 tap gần lý tưởng khi dải cộng hưởng nằm gần 3 kHz. Với máy, vòng bi hay vị trí cảm biến khác, dải cộng hưởng thay đổi thì độ nghiêng biên độ tăng, và sai số Alpha-Max có thể gập vào dải đường bao. Cần hiệu chỉnh lại ωc và dải lọc theo từng hệ thống.
2. **Bằng chứng chỉ trong phạm vi CWRU.** Cùng mẫu vật xuất hiện ở mọi mức tải, nên chưa chứng minh tổng quát hóa sang vòng bi hay máy khác. Đặc trưng Order cần RPM từ nguồn ngoài. Kết luận về tài nguyên chỉ áp dụng cho nền tảng đã đo.

**Giới hạn khác:**
- Bộ lọc dùng chung (BPF, LPF) có thể chiếm phần lớn chu kỳ, khiến lợi ích của khối I/Q chỉ là một phần nhỏ của tổng. Vì vậy chi phí được báo cáo ở hai mức (mục 8.2).
- Hilbert theo khối có méo ở hai đầu khối (FFT tuần hoàn), nên Hilbert Block mô phỏng không trùng tham chiếu toàn file. Mức méo hiện được đo trên PC; cần xác nhận lại với firmware trước khi khái quát sang MCU.
- Với stride đặc trưng 1024 và bước khối Hilbert 2048, cửa sổ cắt qua ranh giới hai khối có thể phải đợi khối tiếp theo hoàn tất. Đo độ trễ từ khi đủ mẫu cho từng cửa sổ đến khi có dự đoán.
- MLP xử lý theo cửa sổ 2048 mẫu, nên vẫn cần bộ đệm đủ lớn. Lợi thế "theo dòng mẫu" chỉ nằm ở tầng DSP.
- File Normal được hạ mẫu 48 → 12 kHz còn file lỗi là gốc 12 kHz; cần kiểm tra ảnh hưởng của resampling, dù mọi pipeline sau đó dùng chung fs 12 kHz.
- Số đỉnh tần số lỗi hợp lệ phụ thuộc độ phân giải phổ và độ nổi bật của đỉnh tham chiếu; Peak Amplitude Error chỉ có ý nghĩa ở nhóm Fault, và các ô không có đỉnh đáng tin cậy được ghi NaN thay vì 0.
- Phạm vi phương pháp: benchmark PC hiện gồm Hybrid, FFT Hilbert toàn file và Hilbert Block mô phỏng; Hilbert-MCU là phương án triển khai tương lai. Square-Law (bình phương rồi LPF) không nằm trong phạm vi; về lý thuyết nó cho đại lượng công suất và sinh méo hài, nên chỉ được nhắc ở phần động cơ.
- IIR All-Pass trực giao (độ lệch biên độ phẳng hơn) là hướng phát triển, không nằm trong phạm vi bắt buộc.

## 12. Lộ trình theo cổng

Các notebook PC đã tạo đầu ra thăm dò cho fidelity (40 file) và phân loại (10 seed). Lượt chạy xác nhận mới dùng các ngưỡng ở mục 10. Phép đo trên board cần firmware theo cấu hình ở mục 8.2.

| Cổng | Nội dung | Điều kiện đi tiếp |
|---|---|---|
| **1 (PC)** | Khóa cấu hình minimax, kiểm tra Hybrid vs FFT Hilbert trên tone và tín hiệu thật; đo nhóm A và D; viết bản Hilbert theo cửa sổ tương ứng Hilbert-MCU | Đạt tiêu chí đã định trước hoặc ghi nhận kết quả âm tính |
| **2 (PC)** | MLP 28 đặc trưng, Hybrid vs Hilbert (toàn file và theo cửa sổ); group k-fold theo file, N = 10 seed dùng chung; nhóm B | Hoàn thành metric file-level và phân tích sai số |
| **3 (MCU, có điều kiện)** | Port Hybrid và Hilbert-MCU sang C trên cùng board; khớp số học PC vs MCU; đo nhóm C | Khớp số học đạt sai số đã định; nếu không có board thì giới hạn kết luận ở PC |

## 13. Tiến trình

- [x] Xác nhận thống kê file theo lớp × tải từ manifest cuối
- [x] Ghi nguồn và cách chọn dải cộng hưởng 2300–3800 Hz (mục 4.4)
- [ ] Đánh giá dải đã khóa trên Test độc lập chưa dùng khi thiết kế (mục 4.4)
- [x] Chốt quy tắc RPM thiếu và provenance trong manifest
- [x] Chốt nguồn dữ liệu của từng nhóm đặc trưng và cấu hình MLP/epoch trước khi benchmark
- [x] Chốt biến thể chính của Envelope Spectrum Error (đề xuất: `ref_norm`) và các ngưỡng độ nổi bật, độ phân giải của Peak Amplitude Error (mục 8.1, A.3 và A.4)
- [x] Chốt ngưỡng ρ₀ = 0,99, x = 0,5 dB, ε = 0,05, δ = 3 điểm phần trăm và η = 20% cho lượt chạy xác nhận mới (mục 10)
- [x] Chốt Hilbert-MCU với N = 2048, `float32` và CMSIS-DSP v1.17.1 (mục 8.2)
- [x] Chốt xử lý biên Hilbert bằng cách giữ toàn bộ mẫu thật trong mỗi khối FFT và dùng stride 1024 khi trích đặc trưng (mục 8.2)
- [x] Sửa và đánh giá nhánh INT8 standardized-input theo file-held-out folds (mục 9.1 và `reports/BaoCao/INT8_FIX_REPORT.md`)
- [ ] Đo MCU: part number STM32F4, xung nhịp, toolchain, cờ biên dịch; nếu không có board thì giới hạn kết luận ở PC

## 14. Trích dẫn

- Dữ liệu: Case Western Reserve University Bearing Data Center.
- Công cụ tham chiếu: `scipy.signal.hilbert` (tham chiếu PC); thư viện FFT trên MCU.
- Related work (xấp xỉ Alpha-Max, Hilbert/giải điều chế đường bao, TinyML cho chẩn đoán vòng bi)
