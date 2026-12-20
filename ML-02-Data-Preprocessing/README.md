# ML-02-Data-Preprocessing — DEAP EEG Emotion Classification

โปรเจกต์สาธิตกระบวนการ **Data Preprocessing**, **EEG Feature Extraction** และ **Clustering / Emotion Classification** ครบทั้ง 10 โมดูล โดยอ้างอิงและรองรับโครงสร้างชุดข้อมูล **EEG Dataset (DEAP-based)** จาก Kaggle: [https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data](https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data)

---

## 1. Dataset Overview & Kaggle Structure (`samnikolas/eeg-dataset/data`)

ชุดข้อมูลบน Kaggle หน้า [Data Tab](https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data) เป็นชุดข้อมูลที่ดัดแปลงจาก **DEAP (Database for Emotion Analysis using Physiological Signals)** สำหรับงานจำแนกอารมณ์จากคลื่นไฟฟ้าสมอง (EEG Emotion Classification) โดยมีรายละเอียดโครงสร้างสำคัญดังนี้:

### 1.1 Experimental Context
- **Participants & Trials:** ผู้เข้าร่วมการทดลอง **32 คน (`S01–S32`)** รับชมมิวสิกวิดีโอ **40 การทดลอง (40 music-video trials)** พร้อมประเมินอารมณ์ตนเองด้วยมาตรวัด **Self-Assessment Manikin (SAM 1–9)** ได้แก่ `valence`, `arousal`, `dominance` (และ `liking`)
- **Sampling Rate & Length:** สัญญาณ EEG มาตรฐาน DEAP บันทึกที่ความถี่ **128 Hz** โดยทั่วไปไฟล์ตัวอย่าง 1 trial มีประมาณ **8,064 จุดเวลา** (63 วินาที × 128 Hz รวมช่วง baseline)
- **Emotion Quadrants (Russell's Circumplex Model):** แบ่งอารมณ์เป็น 4 กลุ่มที่เกณฑ์ `valence = 5.0` และ `arousal = 5.0` ได้แก่ **`HVHA`** (Excited/Happy), **`HVLA`** (Calm/Relaxed), **`LVHA`** (Stressed/Angry) และ **`LVLA`** (Sad/Depressed)

### 1.2 Supported Kaggle File Layouts
โปรเจกต์นี้รองรับรูปแบบไฟล์จริงจาก Kaggle `/data` ทั้งหมดผ่าน [`eeg_data_loader.py`](./eeg_data_loader.py):

| File / Layout | Structure | Supported Function |
| --- | --- | --- |
| **`features_raw.csv`** | **Rows = time-step samples** (เช่น 8,064 แถว), **Columns = 32 EEG channels** เริ่มจาก `Fp1, AF3, F3, F7, ...` (ตัดคอลัมน์ `Unnamed:*` ออกให้อัตโนมัติ) | `load_features_raw_csv(...)` — แบ่งหน้าต่างสัญญาณเป็น epoch และคำนวณ FFT band powers |
| **Per-channel / Per-trial CSVs** | ไฟล์ CSV ที่แยกตาม trial/ผู้ทดลอง โดย **Rows = EEG channels** และ **Columns = time points** | `load_channel_time_file(...)` — แปลงเมทริกซ์ channel×time เป็นแถวฟีเจอร์ + FFT PSD |
| **Separate Label / Rating CSVs** | ไฟล์ป้ายกำกับแยกต่างหากที่มีคอลัมน์ `valence`, `arousal`, `dominance` (และ `liking`) | `merge_labels_file(...)` — รวมคะแนนและสร้างป้ายกลุ่ม `HVHA/HVLA/LVHA/LVLA` |
| **Extracted Kaggle Directory** | โฟลเดอร์ที่แตกไฟล์ `.zip` จาก Kaggle `/data` แล้ว | `load_kaggle_eeg_directory(...)` — ตรวจจับไฟล์ `features_raw.csv` หรือ channel×time และรวม label CSV อัตโนมัติ |
| **Synthetic Fallback (`eeg_emotion_deap.csv`)** | `664 rows × 52 columns` (640 epochs + 24 duplicates, 420 missing cells, EOG/EMG/impedance artifacts) | `ensure_dataset(...)` — สร้างให้อัตโนมัติเมื่อไม่มีไฟล์ Kaggle ในเครื่อง เพื่อให้ทั้ง 10 โมดูลรันได้ทันที |

### 1.3 Standard 32 EEG Channels (International 10–20 System)

| Brain Lobe / Region | Electrodes (Channels) | Typical Emotion / Signal Role |
| --- | --- | --- |
| **Frontal** (หน้าผาก) | `Fp1, Fp2, AF3, AF4, F3, F4, F7, F8, Fz` | Frontal Alpha Asymmetry (Valence) และไวต่อ **EOG** (กระพริบตา) |
| **Central** (กลางศีรษะ) | `FC5, FC1, C3, Cz, C4, FC2, FC6` | Motor cortex และระดับการตื่นตัว (Arousal) |
| **Temporal** (ขมับ) | `T7, T8` | การประมวลผลเสียง และไวต่อ **EMG** (ขากรรไกร/กล้ามเนื้อ) |
| **Parietal** (กระหม่อม) | `CP5, CP1, P3, P7, Pz, P4, P8, CP2, CP6` | ความสนใจและการตอบสนองทางอารมณ์ |
| **Occipital** (ท้ายทอย) | `PO3, O1, Oz, O2, PO4` | คลื่น **Alpha** เด่นชัดเจนในสภาวะสงบ/ผ่อนคลาย (`HVLA`) |

---

## 2. Project Structure

```text
ML-02-Data-Preprocessing/
├── README.md                           # เอกสารโครงการ (English headings + Thai explanations)
├── requirements.txt                    # pandas, numpy, scikit-learn, matplotlib, seaborn
├── .gitignore                          # ข้าม __pycache__/, .venv/, *.pyc และไฟล์ raw ขนาดใหญ่
├── eeg_data_loader.py                  # Loader รองรับ features_raw.csv, channel×time, labels + fallback
├── eeg_emotion_deap.csv                # ชุดข้อมูล DEAP 32ch EEG ตัวอย่าง (รันได้ทันที)
├── main.py                             # สคริปต์หลักเรียกทั้ง 10 โมดูลด้วย subprocess.run
├── 01-missing-data/                    # จัดการค่าว่าง/ขั้วไฟฟ้าหลุด
├── 02-duplicate-noise-outliers/        # แถวซ้ำ, EOG/EMG artifacts และ Distance Metrics
├── 03-scaling-normalization/           # ปรับสเกล EEG (µV) vs PSD vs Impedance (kΩ) และเลือกค่า k
├── 04-encoding-categorical/            # แปลงข้อมูลเมตา DEAP (One-Hot, Ordinal, Label)
├── 05-feature-engineering-selection/   # สกัด FAA, Hemispheric Asymmetry, DE proxy, Ratios, MI, PCA
├── 06-data-transformation/             # ลดความเบ้ขวาของ PSD band powers และ Impedance
├── 07-unstructured-data/               # บันทึกสังเกต EEG (TF-IDF, SVD, Cosine vs Multimodal)
├── 08-train-val-test-split-leakage/    # Stratified vs Subject-Wise Split & Valence/Arousal RMSE
├── 09-reading-file-formats/            # เปรียบเทียบ CSV, TSV, JSON, JSONL, SQLite
└── 10-data-cleaning/                   # End-to-End Pipeline + Russell Circumplex + Benchmarks
```

แต่ละโมดูลมี `load_data.py` (ใช้ `pathlib.Path(__file__).resolve().parent.parent` และตรวจหา `features_raw.csv` ก่อน `eeg_emotion_deap.csv`), `plot_result.py`, `main.py` และโฟลเดอร์ `outputs/`

---

## 3. Six-Step Workflow

### Step 1 — Clustering Principles, Distance Metrics & Key Factors
หลักการของ **Clustering** (Unsupervised Learning) คือจัดกลุ่ม epoch ที่มีรูปแบบสัญญาณคล้ายกันให้อยู่กลุ่มเดียวกัน โดยตัววัดระยะห่างหลักที่ใช้เปรียบเทียบมีดังนี้:
- **Euclidean Distance (L2):** $d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_i (x_i - y_i)^2}$ — เหมาะกับข้อมูลต่อเนื่องที่ปรับสเกลแล้ว แต่อ่อนไหวต่อสเกลหน่วยวัด (เช่น `impedance_kohm`) และ outliers
- **Manhattan Distance (L1):** $d(\mathbf{x}, \mathbf{y}) = \sum_i |x_i - y_i|$ — ทนทานต่อค่าผิดปกติในบางขั้วไฟฟ้าได้ดีกว่า L2
- **Cosine Similarity / Distance:** $1 - \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}$ — วัดจากมุม/สัดส่วนข้าม 32 ช่องสัญญาณ EEG และเวกเตอร์ข้อความ TF-IDF จึงทนทานต่อความต่างของแอมพลิจูดระหว่างผู้ทดลอง

**ปัจจัยที่มีผลต่อผลลัพธ์:** (1) Feature Scaling ระหว่าง µV, PSD และ kΩ, (2) Physiological Artifacts เช่น EOG/EMG spikes, (3) จำนวนกลุ่ม $k$ (DEAP มี 4 quadrants), และ (4) ความหนาแน่น/สัญญาณรบกวน (Density & Noise)

### Step 2 — Data Preparation Across 10 Modules
1. **`01-missing-data`:** จำลองการหลุดติดต่อของขั้วไฟฟ้า (สูงสุด ~5.3%) เปรียบเทียบ Drop Rows, Mean, Median, Zero Fill และ `KNNImputer(k=5)`
2. **`02-duplicate-noise-outliers`:** ตรวจพบ **24 duplicate epochs**, **9 impossible age rows**, **22 EOG spikes**, **12 EMG spikes** และเทียบ Z-score, IQR (`1.5×IQR` Clipping) กับ Isolation Forest (5%)
3. **`03-scaling-normalization`:** เปรียบเทียบ Unscaled, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `L2 Normalizer` และกราฟเลือกค่า `k=2..8`
4. **`04-encoding-categorical`:** ทำความสะอาดข้อความและแปลง `OneHotEncoder` (`gender, session, stimulus_genre, dominant_region`), `OrdinalEncoder` (`electrode_quality: Noisy < Fair < Good`) และ `LabelEncoder` (`emotion_label`) **โดยกันคอลัมน์ `valence/arousal/dominance/liking` ออกจากฟีเจอร์เพื่อป้องกัน Label Leakage**
5. **`05-feature-engineering-selection`:** สกัดฟีเจอร์ทางประสาทวิทยา 18 ตัว (`faa_f4_f3`, `faa_af4_af3`, `hemispheric_asym`, regional means, Differential Entropy proxy, `alpha_beta_ratio`, `theta_beta_ratio`, `gamma_alpha_ratio`, `engagement_index`, `total_band_power`, `eeg_spatial_rms`) แล้วคัดด้วย VarianceThreshold, Mutual Information และ PCA
6. **`06-data-transformation`:** ลดความเบ้ขวาของ `delta/theta/alpha/beta/gamma_power` และ `impedance_kohm` ด้วย `log1p`, `sqrt`, `Yeo-Johnson` และ `Quantile (Normal)`
7. **`07-unstructured-data`:** แปลงบันทึกการสังเกต `clinical_notes` เป็น TF-IDF (1–2 gram), SVD 2D/8D และเปรียบเทียบ Cosine vs Euclidean กับ Multimodal Fusion
8. **`08-train-val-test-split-leakage`:** เปรียบเทียบ Leaky Split (fit ก่อนแบ่ง + แถวซ้ำ) กับ Stratified 60/20/20 Split และ **Subject-Wise Split (`GroupShuffleSplit` ตาม `subject_id`)**
9. **`09-reading-file-formats`:** เปรียบเทียบขนาดไฟล์ เวลาเขียน/อ่าน และความสอดคล้องของ Silhouette บน CSV, TSV, JSON, JSONL และ SQLite
10. **`10-data-cleaning`:** Pipeline ทำความสะอาดครบวงจร ส่งออก `cleaned_eeg_emotion_deap.csv` (640 epochs, 0 duplicates, 0 missing)

### Step 3 — Clustering, Classification & Regression Models
- **Clustering:** `K-Means (k=4)`, `Agglomerative Clustering (Ward / Average)`, `DBSCAN (eps=5.2, min_samples=6)`
- **Classification (EEG-only, no affect leakage):** `LogisticRegression`, `RandomForestClassifier` ทำนาย 4 quadrants (`HVHA, HVLA, LVHA, LVLA`)
- **Regression (EEG-only):** `Ridge(alpha=1.0)` ทำนายคะแนนต่อเนื่อง `valence` และ `arousal` วัดด้วย **RMSE**

### Step 4 — Experimental Results & Evaluation Metrics
ตัวชี้วัดที่ใช้: `Silhouette Score` (สูง=ดี), `Davies-Bouldin Index (DBI)` (ต่ำ=ดี), `Calinski-Harabasz Index (CH)` (สูง=ดี), `Accuracy`, `Precision`, `Recall`, `Macro F1-score` และ `RMSE`

#### Module 01 — Missing Data (`imputation_clustering_metrics.csv`)
| Strategy | Rows | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drop Rows | 428 | **0.1889** | **1.9230** | 91.54 | 0.9953 | 0.9950 |
| Mean Impute | 664 | 0.1777 | 2.0132 | 132.39 | 0.9970 | 0.9970 |
| Median Impute | 664 | 0.1774 | 2.0154 | 132.15 | 0.9970 | 0.9970 |
| Zero Fill | 664 | 0.1756 | 2.0288 | 130.87 | 0.9970 | 0.9970 |
| **KNN Impute (k=5)** | **664** | **0.1822** | **1.9794** | **136.04** | **0.9970** | **0.9970** |

#### Module 02 — Duplicates & EOG/EMG Artifacts (`denoising_clustering_metrics.csv`)
| Stage | Rows | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw (dups + spikes) | 664 | 0.1774 | 2.0154 | 132.15 | 0.9970 | 0.9970 |
| Deduplicated | 640 | 0.1773 | 2.0187 | 126.64 | 0.9969 | 0.9969 |
| **Dedup + IQR Clipped** | **640** | **0.2058** | **1.8244** | **165.05** | **1.0000** | **1.0000** |
| Dedup + IsolationForest Drop | 608 | 0.1842 | 1.9745 | 125.23 | 0.9967 | 0.9968 |

Distance Metrics (Cleaned): **Euclidean** Sil=`0.2082`, **Manhattan** Sil=`0.2127`, **Cosine** Sil=`0.3784`

#### Module 03 — Scaling & Normalization (`scaling_comparison_metrics.csv`)
| Scaler | Inertia | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unscaled (`impedance` dominates) | 1,749,382.39 | 0.2243 | 1.4642 | 280.43 | 0.6312 | **0.5539** |
| **StandardScaler** | 13,674.02 | 0.2058 | 1.8244 | 165.05 | **1.0000** | **1.0000** |
| **MinMaxScaler** | 535.93 | **0.2110** | **1.7780** | **169.46** | **0.9984** | **0.9984** |
| RobustScaler | 7,255.35 | 0.2017 | 1.8357 | 160.11 | 0.9984 | 0.9984 |
| L2 Normalizer | 63.80 | 0.1786 | 1.8285 | 157.35 | 0.9844 | 0.9844 |

#### Module 04 — Metadata Encoding (`encoding_metrics.csv`)
| Encoding | Features | K-Means Sil | DBI | LogReg Acc | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| EEG Numeric Only | 39 | **0.1708** | **2.0684** | 0.9969 | 0.9969 |
| EEG + Ordinal All | 44 | 0.1605 | 2.1578 | **0.9984** | **0.9984** |
| EEG + OHE/Ordinal | 55 | 0.1406 | 2.3445 | **0.9984** | **0.9984** |

#### Module 05 — Feature Extraction, Selection & PCA (`selection_clustering_metrics.csv`)
ฟีเจอร์ Top-7 Mutual Information ทั้งหมดเป็นฟีเจอร์ EEG ที่สกัดขึ้นเอง (`occipital_mean` 0.9060, `central_mean` 0.7894, `parietal_mean` 0.7055, `engagement_index` 0.6191, `gamma_alpha_ratio` 0.5794, `alpha_beta_ratio` 0.5498, `hemispheric_asym` 0.5457)

| Feature Set | Features | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw 32ch + Bands | 37 | 0.2098 | 1.8047 | 169.15 | 1.0000 | 1.0000 |
| Extracted EEG Only | 18 | 0.2512 | 1.5493 | 202.89 | 0.9953 | 0.9953 |
| Combined | 55 | 0.2231 | 1.7039 | 179.38 | 1.0000 | 1.0000 |
| **Top-10 MI Selected** | **10** | **0.4246** | **0.9611** | **564.11** | **0.9938** | **0.9938** |
| **PCA (6 Components)** | **6** | **0.4980** | **0.7972** | **779.97** | **1.0000** | **1.0000** |

#### Module 06 — PSD & Impedance Transformation (`skewness_comparison.csv`)
ความเบ้ (Skewness) ลดลงชัดเจน เช่น `delta_power`: `7.8083 → 0.8135 (Log1p) → 0.0354 (Yeo-Johnson)`, `alpha_power`: `5.9672 → 0.6640 (Log1p) → 0.0209 (Yeo-Johnson)`, `impedance_kohm`: `4.2142 → 0.7863 (Log1p) → -0.0526 (Yeo-Johnson)` พร้อมเพิ่ม Silhouette จาก `0.1773` → **`0.1935`** (Yeo-Johnson) และ CH จาก `126.64` → **`143.41`** (Log1p)

#### Module 07 — Unstructured Clinical Notes & Multimodal Fusion (`unstructured_metrics.csv`)
| Representation | Sil (Cosine) | Sil (Euclidean) | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Clinical Notes (TF-IDF) | 0.2974 | **0.2757** | 0.4472 | 0.4440 |
| 32ch EEG + Bands Only | **0.3566** | 0.1839 | 0.9967 | 0.9967 |
| **Multimodal (EEG+TF-IDF)** | 0.3433 | 0.1761 | **0.9984** | **0.9984** |

#### Module 08 — Split, Leakage Prevention & Regression RMSE (`split_leakage_metrics.csv`, `regression_rmse_summary.csv`)
| Scenario | Val Acc | Test Acc | Precision | Recall | Macro F1 | K-Means Sil |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leaky (Full Fit + Dups) | 0.9850 | 0.9925 | 0.9926 | 0.9926 | 0.9925 | 0.3196 |
| Stratified Split (LogReg) | 0.9922 | 0.9844 | 0.9853 | 0.9844 | 0.9844 | **0.3591** |
| Stratified Split (RF) | 1.0000 | 0.9844 | 0.9853 | 0.9844 | 0.9844 | **0.3591** |
| **Subject-Wise Split (LogReg)** | **1.0000** | **0.9929** | **0.9931** | **0.9929** | **0.9929** | **0.3587** |

- **Ridge Regression RMSE** (EEG-only):
  - `valence`: Stratified = **1.0695**, Subject-Wise = **1.2256**
  - `arousal`: Stratified = **1.0901**, Subject-Wise = **1.1621**

#### Module 09 — File Format Benchmark (`format_benchmark.csv`)
| Format | Size (KB) | Write (ms) | Read (ms) | Silhouette | Shape Match |
| --- | ---: | ---: | ---: | ---: | :---: |
| CSV | **243.28** | 17.35 | 7.85 | 0.1810 | True |
| TSV | **243.28** | 16.13 | 8.33 | 0.1810 | True |
| JSON | 695.04 | **5.47** | 18.55 | 0.1810 | True |
| JSONL | 528.78 | 8.08 | 20.13 | 0.1810 | True |
| SQLite | 328.00 | 32.98 | **7.74** | 0.1810 | True |

#### Module 10 — Final Cleaned Pipeline Benchmark (`final_clustering_benchmark.csv`)
| Algorithm | Clusters | Noise | Silhouette | DBI | CH Index | Accuracy | Precision | Recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **K-Means (k=4)** | 4 | 0 | 0.2132 | 1.7889 | 171.32 | **0.9984** | **0.9984** | **0.9984** | **0.9984** |
| Agglomerative (Ward) | 4 | 0 | 0.2122 | 1.7963 | 170.50 | 0.9938 | 0.9938 | 0.9938 | 0.9937 |
| DBSCAN (eps=5.2) | 2 | 67 | **0.2567** | **1.4155** | **190.91** | 0.4766 | 0.3308 | 0.4766 | 0.3598 |

Distance Metrics (32ch EEG + 5 Bands): **Euclidean** Sil=`0.2095`, **Manhattan** Sil=`0.2101`, **Cosine** Sil=`0.3903`

### Step 5 — Discussion, Limitations & Real-World Applications

#### Key Insights
- **Scaling prevents dominance:** เมื่อไม่ปรับสเกล ค่า `impedance_kohm` ครอบงำระยะทาง Euclidean ทำให้ K-Means Macro F1 ลดลงเหลือ `0.5539` แต่เมื่อใช้ `StandardScaler` เพิ่มเป็น **`1.0000`**
- **Feature extraction & reduction matter:** Top-10 MI และ PCA (6 องค์ประกอบ) ยกระดับ Silhouette จาก `0.2098` → **`0.4246–0.4980`** และเพิ่ม CH Index กว่า **4.6 เท่า** (`169.15 → 779.97`)
- **Cosine excels on multichannel EEG:** ได้ Silhouette `0.3903` สูงกว่า Euclidean (`0.2095`) เกือบ 2 เท่าเพราะจับรูปแบบสัดส่วนระหว่างขั้วไฟฟ้า
- **Subject-wise evaluation reveals true generalization:** ค่า RMSE ของ `valence` และ `arousal` เพิ่มขึ้นเมื่อประเมินกับผู้ทดลองคนใหม่ (`1.0695 → 1.2256`, `1.0901 → 1.1621`)

#### Limitations
- ชุดข้อมูลตัวอย่าง `eeg_emotion_deap.csv` สร้างด้วยรูปแบบจำลองเพื่อการเรียนรู้ Pipeline; **ข้อมูล DEAP จริงจาก Kaggle มีสัญญาณรบกวน (noise), non-stationarity และ inter-subject variability สูงกว่ามาก** จึงควรเพิ่ม Bandpass Filter (4–45 Hz), Notch Filter (50/60 Hz), ICA และ Baseline Subtraction
- K-Means ต้องกำหนดค่า $k$ ล่วงหน้า ส่วน DBSCAN ไม่เหมาะกับข้อมูล 37 มิติหากไม่ลดมิติก่อน

#### Real-World Applications
- **Brain-Computer Interface (BCI) & Affective Computing:** ระบบตรวจจับความเครียด ความเหนื่อยล้า หรือปรับสื่อ/เกมตามอารมณ์แบบเรียลไทม์
- **Healthcare & Neuromarketing:** ประเมินการตอบสนอง `valence`/`arousal` ต่อการบำบัด ดนตรี หรือสื่อโฆษณา
- **General Multichannel Sensor Pipelines:** นำ `eeg_data_loader.py` และ 10 โมดูลไปปรับใช้กับ ECG, EMG, GSR และเซนเซอร์ IoT ได้ทันที

### Step 6 — Installation, Usage, Real Kaggle Integration & Git Commands

#### Installation & Execution
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

#### Loading Real Kaggle Files (`samnikolas/eeg-dataset/data`)
1. **วางไฟล์ `features_raw.csv` โดยตรง** ในรากโปรเจกต์ `ML-02-Data-Preprocessing/` (สคริปต์ `load_data.py` ทุกโมดูลจะตรวจจับอัตโนมัติ) หรือแปลงเป็น epoch features ด้วย:
   ```python
   from eeg_data_loader import inspect_dataset_schema, load_features_raw_csv

   df_epochs = load_features_raw_csv("features_raw.csv", window_size=128, step=128, sampling_rate_hz=128.0)
   print(inspect_dataset_schema(df_epochs))
   ```
2. **โหลดทั้งโฟลเดอร์ที่แตกไฟล์ `.zip` จาก Kaggle** (รวมไฟล์ channel×time และ label CSV แยกกัน):
   ```python
   from eeg_data_loader import load_kaggle_eeg_directory

   df_kaggle = load_kaggle_eeg_directory("path/to/kaggle_eeg_folder", sampling_rate_hz=128.0)
   ```

#### Git Commands (`Machine-Learning` Repository)
```powershell
git init
git add .
git commit -m "Update ML-02-Data-Preprocessing for Kaggle samnikolas/eeg-dataset/data structure"
git branch -M main
git remote add origin https://github.com/nattapum21/Machine-Learning.git
git push -u origin main
```

---

## Summary
โปรเจกต์ `ML-02-Data-Preprocessing` รองรับโครงสร้างจริงของชุดข้อมูล Kaggle [`samnikolas/eeg-dataset/data`](https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data) ครบทั้งรูปแบบ `features_raw.csv` (time×32ch), ไฟล์ channel×time และ label CSV แยกต่างหาก พร้อมข้อมูลสังเคราะห์อัตโนมัติ ผ่านการทดสอบ **`10/10` โมดูล** (~29.3 วินาที) และเอกสารภาษาไทยที่มีหัวข้อภาษาอังกฤษชัดเจนครบทั้ง 6 ขั้นตอน
