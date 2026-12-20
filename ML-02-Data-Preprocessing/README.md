# ML-02-Data-Preprocessing (DEAP EEG Emotion Classification)

โปรเจกต์สาธิตกระบวนการ **การเตรียมข้อมูล (Data Preprocessing)**, **การสกัดคุณลักษณะสัญญาณคลื่นไฟฟ้าสมอง (EEG Feature Extraction)** และ **การจัดกลุ่ม/จำแนกอารมณ์ (Clustering & Emotion Classification)** ครบ 10 โมดูล โดยมุ่งเน้นชุดข้อมูล **EEG Emotion Classification / DEAP Dataset** จาก Kaggle ([samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset))

---

## บริบทชุดข้อมูล DEAP (Database for Emotion Analysis using Physiological Signals)

- **การทดลอง DEAP:** บันทึกสัญญาณสรีรวิทยา EEG จาก **32 ช่องสัญญาณ** ตามมาตรฐานสากล 10–20 (`Fp1, AF3, F3, F7, FC5, FC1, C3, T7, CP5, CP1, P3, P7, PO3, O1, Oz, O2, PO4, P4, P8, CP6, CP2, C4, T8, FC6, FC2, F4, F8, AF4, Fp2, Fz, Cz, Pz`) ขณะผู้เข้าร่วม **32 คน (`S01–S32`)** รับชมมิวสิกวิดีโอ **40 การทดลอง (Trials 1–40)** พร้อมประเมินอารมณ์ตนเองด้วย **Self-Assessment Manikin (SAM 1–9)**: `valence`, `arousal`, `dominance` (และ `liking`)
- **แบบจำลองอารมณ์ของรัสเซลล์ (Russell's Circumplex Model):** แบ่งอารมณ์ออกเป็น 4 กลุ่ม (Quadrants) ที่เกณฑ์ `valence = 5.0` และ `arousal = 5.0`:
  - **`HVHA`** (High Valence, High Arousal): ตื่นเต้น / มีความสุข (Excited / Happy)
  - **`HVLA`** (High Valence, Low Arousal): สงบ / ผ่อนคลาย (Calm / Relaxed)
  - **`LVHA`** (Low Valence, High Arousal): เครียด / โกรธ (Stressed / Angry)
  - **`LVLA`** (Low Valence, Low Arousal): เศร้า / อ่อนล้า (Sad / Depressed)
- **การรองรับไฟล์ Kaggle จริงและข้อมูลสังเคราะห์:**
  - ไฟล์ [`eeg_data_loader.py`](./eeg_data_loader.py) มีฟังก์ชันสำหรับอ่าน:
    - ไฟล์ **channel-by-time CSV** ที่แยกตามบุคคล/trial (แถว = ช่องสัญญาณ EEG `Fp1..Pz`, คอลัมน์ = จุดเวลา sampling rate 128 Hz) ผ่าน `load_channel_time_file(...)` พร้อมคำนวณ FFT band powers อัตโนมัติ
    - ไฟล์ **label/ratings แยกต่างหาก** (`valence`, `arousal`, `dominance`, `liking`) ผ่าน `merge_labels_file(...)`
    - ไฟล์ feature รวมที่เตรียมไว้แล้วอย่าง `features_raw.csv` (หากนำมาวางไว้ที่รากโปรเจกต์ `load_data.py` ทุกโมดูลจะตรวจจับและใช้งานให้อัตโนมัติ)
  - หากไม่พบไฟล์ Kaggle จริงในเครื่อง `main.py` จะเรียก `ensure_dataset(...)` เพื่อสร้างชุดข้อมูลสังเคราะห์ [`eeg_emotion_deap.csv`](./eeg_emotion_deap.csv) (`664 แถว × 52 คอลัมน์` = 640 epochs จาก 32 ผู้ทดลอง + 24 แถวซ้ำ, 420 ค่าว่าง, EOG eye-blink spikes บน `Fp1/Fp2/AF3/AF4`, EMG jaw spikes บน `T7/T8`, impedance spikes และคลื่นความถี่ `delta/theta/alpha/beta/gamma`) เพื่อให้ทุกโมดูลรันได้ทันทีโดยไม่พัง

---

## โครงสร้างโปรเจกต์

```text
ML-02-Data-Preprocessing/
├── README.md                           # เอกสารภาษาไทยอธิบายครบทั้ง 6 ขั้นตอน
├── requirements.txt                    # pandas, numpy, scikit-learn, matplotlib, seaborn
├── .gitignore                          # ข้าม __pycache__/, .venv/, *.pyc และไฟล์ดิบขนาดใหญ่
├── eeg_data_loader.py                  # ตัวโหลด Kaggle DEAP (channel×time, labels) + ตัวสร้างข้อมูลสังเคราะห์
├── eeg_emotion_deap.csv                # ชุดข้อมูล DEAP 32ch EEG ตัวอย่าง (สร้างอัตโนมัติได้)
├── main.py                             # สคริปต์หลักรันทั้ง 10 โมดูลด้วย subprocess.run
├── 01-missing-data/                    # ค่าว่าง/สัญญาณขั้วไฟฟ้าหลุด (Drop, Mean, Median, Zero, KNN)
├── 02-duplicate-noise-outliers/        # Epoch ซ้ำ, EOG/EMG artifacts, IQR clipping และ Distance Metrics
├── 03-scaling-normalization/           # ปรับสเกล EEG (µV) vs PSD vs Impedance (kΩ) และเลือกค่า k
├── 04-encoding-categorical/            # แปลงข้อมูลเมตา DEAP (gender, genre, region, electrode_quality)
├── 05-feature-engineering-selection/   # สกัด FAA, Hemispheric Asymmetry, DE proxy, Band Ratios, MI & PCA
├── 06-data-transformation/             # ลดความเบ้ขวาของ PSD band powers & impedance ด้วย Log1p/Yeo-Johnson
├── 07-unstructured-data/               # วิเคราะห์บันทึกสังเกต EEG (TF-IDF, SVD, Cosine vs Multimodal)
├── 08-train-val-test-split-leakage/    # Stratified vs Subject-Wise Split (กัน subject leakage) & RMSE
├── 09-reading-file-formats/            # เปรียบเทียบ CSV, TSV, JSON, JSONL และ SQLite
└── 10-data-cleaning/                   # Pipeline ทำความสะอาดครบวงจร + Russell Circumplex + Benchmark
```

ทุกโมดูลประกอบด้วย `load_data.py` (อ้างอิงพาธด้วย `pathlib.Path(__file__).resolve().parent.parent`), `plot_result.py`, `main.py` และโฟลเดอร์ `outputs/`

---

## ขั้นตอนที่ 1: หลักการ Clustering, การวัดระยะห่าง และปัจจัยที่มีผลต่อสัญญาณ EEG

### 1.1 Distance / Similarity Metrics
- **Euclidean Distance (L2):** $d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_i (x_i - y_i)^2}$ — เหมาะกับข้อมูลต่อเนื่องที่ปรับสเกลแล้ว แต่ไวต่อค่า Impedance ที่มีหน่วยใหญ่กว่า EEG และไวต่อ EOG/EMG spikes
- **Manhattan Distance (L1):** $d(\mathbf{x}, \mathbf{y}) = \sum_i |x_i - y_i|$ — ทนทานต่อสัญญาณรบกวนในบางขั้วไฟฟ้าได้ดีกว่า L2
- **Cosine Similarity / Distance:** $1 - \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}$ — วัดจากมุม/รูปแบบสัมพัทธ์ของ 32 ช่องสัญญาณ EEG และเวกเตอร์ TF-IDF จึงทนทานต่อความแรงสัญญาณที่ต่างกันระหว่างผู้ทดลอง (Inter-subject amplitude shift)

### 1.2 ปัจจัยสำคัญต่อผลลัพธ์ Clustering ในงาน EEG
1. **Feature Scaling:** ค่า `impedance_kohm` (ระดับ 50–1,100 kΩ) มีสเกลใหญ่กว่าแรงดัน EEG (µV) และพลังงานคลื่น PSD มาก หากไม่ปรับสเกล K-Means จะแบ่งกลุ่มตามความต้านทานขั้วไฟฟ้าแทนอารมณ์
2. **Physiological Artifacts (Outliers & Noise):** สัญญาณกระพริบตา (**EOG** บน `Fp1, Fp2, AF3, AF4`) และกล้ามเนื้อขากรรไกร (**EMG** บน `T7, T8`) ดึงจุดศูนย์กลาง (Centroid) ของกลุ่มให้คลาดเคลื่อน
3. **จำนวนกลุ่ม ($k$):** ชุด DEAP แบ่งตาม Russell's Circumplex ได้ **4 กลุ่ม (`HVHA, HVLA, LVHA, LVLA`)** จึงทดสอบ $k=2..8$ เปรียบเทียบด้วย Elbow Inertia และ Silhouette Score
4. **ความหนาแน่นและสัญญาณรบกวน (Density & Noise):** DBSCAN ช่วยตรวจจับ Epoch ผิดปกติ (`label = -1`) ได้ แต่อ่อนไหวต่อค่า `eps` ในพื้นที่มิติสูง (37 มิติ)

---

## ขั้นตอนที่ 2: การเตรียมชุดข้อมูล EEG (Data Preparation)

1. **`01-missing-data`:** จำลองสัญญาณขั้วไฟฟ้าหลุด (สูงสุด ~5.3% ที่ `beta_power`, `T7`, `Fp1`, `alpha_power`, `impedance_kohm`) และเปรียบเทียบ `Drop Rows`, `Mean`, `Median`, `Zero Fill`, `KNNImputer (k=5)`
2. **`02-duplicate-noise-outliers`:** ตรวจพบ **24 epoch ซ้ำ**, **9 แถวอายุผิดปกติ**, **22 EOG spikes**, **12 EMG spikes**, และเปรียบเทียบ `Z-score`, `IQR (1.5×IQR) Clipping` กับ `Isolation Forest (5%)`
3. **`03-scaling-normalization`:** เปรียบเทียบ `Unscaled`, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `L2 Normalizer` บน 32ch EEG + 5 bands + impedance
4. **`04-encoding-categorical`:** ทำความสะอาดข้อความ (`male `/`FEMALE` → `Male`/`Female`, ` noisy ` → `Noisy`) และแปลงด้วย `OneHotEncoder` (`gender, session, stimulus_genre, dominant_region`), `OrdinalEncoder` (`electrode_quality: Noisy < Fair < Good`) และ `LabelEncoder` (target `emotion_label` เท่านั้น) **โดยไม่นำค่า `valence/arousal/dominance/liking` เข้าฟีเจอร์เพื่อป้องกัน Label Leakage**
5. **`05-feature-engineering-selection`:** สกัดคุณลักษณะด้านประสาทวิทยา 18 ตัวจาก 32 ช่อง + 5 bands:
   - **Frontal Alpha Asymmetry (FAA):** `F4 - F3`, `AF4 - AF3` และ `hemispheric_asym` (ขวา − ซ้าย)
   - **Regional Mean Potentials:** `frontal_mean`, `central_mean`, `temporal_mean`, `parietal_mean`, `occipital_mean`
   - **Differential Entropy (DE) Proxy:** $0.5 \ln(2\pi e \cdot \sigma^2)$ รายกลีบสมอง
   - **Spectral Band Ratios:** `alpha_beta_ratio`, `theta_beta_ratio`, `gamma_alpha_ratio`, `engagement_index = ln(1 + beta/(alpha+theta))`, `total_band_power`, `eeg_spatial_rms`
   - คัดเลือกด้วย `VarianceThreshold`, `Mutual Information` และลดมิติด้วย `PCA`
6. **`06-data-transformation`:** ลดความเบ้ขวาของ PSD band powers (`delta, theta, alpha, beta, gamma`) และ `impedance_kohm` ด้วย `log1p`, `sqrt`, `Yeo-Johnson`, `Quantile (Normal)`
7. **`07-unstructured-data`:** แปลงบันทึกการสังเกต `clinical_notes` เป็น TF-IDF (unigram+bigram), ลดมิติด้วย SVD และเทียบ `TF-IDF Only` vs `32ch EEG + Bands` vs `Multimodal Fusion`
8. **`08-train-val-test-split-leakage`:** เปรียบเทียบ **Leaky Split** (fit preprocessing + แถวซ้ำทั้งชุดก่อนแบ่ง) กับ **Stratified 60/20/20 Split** และ **Subject-Wise Split (`GroupShuffleSplit` ตาม `subject_id`)** เพื่อไม่ให้ผู้ทดลองคนเดียวกันปนอยู่ทั้งชุด train และ test
9. **`09-reading-file-formats`:** เปรียบเทียบขนาดไฟล์ เวลาเขียน/อ่าน และความสอดคล้องของ Silhouette บน **CSV, TSV, JSON, JSONL, SQLite**
10. **`10-data-cleaning`:** Pipeline ครบวงจร สร้างไฟล์ `cleaned_eeg_emotion_deap.csv` (640 epochs, 0 แถวซ้ำ, 0 ค่าว่าง) และ Benchmark อัลกอริทึม + Distance Metrics

---

## ขั้นตอนที่ 3: อัลกอริทึมการเรียนรู้และการจัดกลุ่ม

- **Clustering:** `K-Means (k=4)`, `Agglomerative Clustering (Ward / Average)` สำหรับเทียบ Distance Metrics (`Euclidean`, `Manhattan`, `Cosine`), และ `DBSCAN (eps=5.2, min_samples=6)`
- **Classification (ไม่ใช้ค่า affect score):** `LogisticRegression`, `RandomForestClassifier` ทำนายกลุ่มอารมณ์ `HVHA/HVLA/LVHA/LVLA` จากสัญญาณ EEG เท่านั้น
- **Regression (ไม่ใช้ค่า affect score):** `Ridge(alpha=1.0)` ทำนายคะแนนต่อเนื่อง **`valence`** และ **`arousal`** จากสัญญาณ EEG พร้อมวัดค่า **RMSE**

---

## ขั้นตอนที่ 4: ผลการทดลองและตัวชี้วัดประสิทธิภาพ

ตัวชี้วัด: `Silhouette Score` (สูง=ดี), `Davies-Bouldin Index` (ต่ำ=ดี), `Calinski-Harabasz Index` (สูง=ดี), `Accuracy`, `Precision`, `Recall`, `Macro F1-score` และ `RMSE`

### 01 — Missing Data (`imputation_clustering_metrics.csv`)
| กลยุทธ์ | Epochs | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drop Rows | 428 | **0.1889** | **1.9230** | 91.54 | 0.9953 | 0.9950 |
| Mean Impute | 664 | 0.1777 | 2.0132 | 132.39 | 0.9970 | 0.9970 |
| Median Impute | 664 | 0.1774 | 2.0154 | 132.15 | 0.9970 | 0.9970 |
| Zero Fill | 664 | 0.1756 | 2.0288 | 130.87 | 0.9970 | 0.9970 |
| **KNN Impute (k=5)** | **664** | **0.1822** | **1.9794** | **136.04** | **0.9970** | **0.9970** |

### 02 — Duplicate Epochs & EOG/EMG Artifacts (`denoising_clustering_metrics.csv`)
| ขั้นตอน | Epochs | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw (dups + EOG/EMG spikes) | 664 | 0.1774 | 2.0154 | 132.15 | 0.9970 | 0.9970 |
| Deduplicated | 640 | 0.1773 | 2.0187 | 126.64 | 0.9969 | 0.9969 |
| **Dedup + IQR Clipped** | **640** | **0.2058** | **1.8244** | **165.05** | **1.0000** | **1.0000** |
| Dedup + IsolationForest Drop | 608 | 0.1842 | 1.9745 | 125.23 | 0.9967 | 0.9968 |

- เทียบ Distance Metrics (Cleaned): **Euclidean** Sil=`0.2082`, **Manhattan** Sil=`0.2127`, **Cosine** Sil=`0.3784`

### 03 — Scaling & Normalization (`scaling_comparison_metrics.csv`)
| วิธีปรับสเกล | Inertia | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unscaled (`impedance` กลบ) | 1,749,382.39 | 0.2243 | 1.4642 | 280.43 | 0.6312 | **0.5539** |
| **StandardScaler** | 13,674.02 | 0.2058 | 1.8244 | 165.05 | **1.0000** | **1.0000** |
| **MinMaxScaler** | 535.93 | **0.2110** | **1.7780** | **169.46** | **0.9984** | **0.9984** |
| RobustScaler | 7,255.35 | 0.2017 | 1.8357 | 160.11 | 0.9984 | 0.9984 |
| L2 Normalizer | 63.80 | 0.1786 | 1.8285 | 157.35 | 0.9844 | 0.9844 |

### 04 — Metadata Encoding (`encoding_metrics.csv`, ไม่มี affect-score leakage)
| ชุดฟีเจอร์ | มิติ | K-Means Sil | DBI | LogReg Acc | LogReg Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| EEG Numeric Only | 39 | **0.1708** | **2.0684** | 0.9969 | 0.9969 |
| EEG + Ordinal All | 44 | 0.1605 | 2.1578 | **0.9984** | **0.9984** |
| EEG + OHE/Ordinal | 55 | 0.1406 | 2.3445 | **0.9984** | **0.9984** |

### 05 — EEG Feature Extraction, Selection & PCA (`selection_clustering_metrics.csv`)
ฟีเจอร์ที่ติด **Top-7 Mutual Information ทั้งหมดเป็นฟีเจอร์ EEG ที่สกัดขึ้นเอง**: `occipital_mean` (0.9060), `central_mean` (0.7894), `parietal_mean` (0.7055), `engagement_index` (0.6191), `gamma_alpha_ratio` (0.5794), `alpha_beta_ratio` (0.5498), `hemispheric_asym` (0.5457)

| ชุดฟีเจอร์ | มิติ | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw 32ch + Bands | 37 | 0.2098 | 1.8047 | 169.15 | 1.0000 | 1.0000 |
| Extracted EEG Only | 18 | 0.2512 | 1.5493 | 202.89 | 0.9953 | 0.9953 |
| Combined | 55 | 0.2231 | 1.7039 | 179.38 | 1.0000 | 1.0000 |
| **Top-10 MI Selected** | **10** | **0.4246** | **0.9611** | **564.11** | **0.9938** | **0.9938** |
| **PCA (6 Components)** | **6** | **0.4980** | **0.7972** | **779.97** | **1.0000** | **1.0000** |

### 06 — PSD & Impedance Transformation (`skewness_comparison.csv`)
- ความเบ้ (Skewness) ลดลงอย่างมาก เช่น `delta_power`: `7.8083 → 0.8135 (Log1p) → 0.0354 (Yeo-Johnson)`, `alpha_power`: `5.9672 → 0.6640 (Log1p) → 0.0209 (Yeo-Johnson)`, `impedance_kohm`: `4.2142 → 0.7863 (Log1p) → -0.0526 (Yeo-Johnson)`
- Silhouette เพิ่มจาก `0.1773 (Raw)` → **`0.1935 (Yeo-Johnson)`** และ CH Index จาก `126.64` → **`143.41 (Log1p)`**

### 07 — Clinical EEG Notes & Multimodal Fusion (`unstructured_metrics.csv`)
| Representation | Sil (Cosine) | Sil (Euclidean) | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Clinical Notes (TF-IDF) | 0.2974 | **0.2757** | 0.4472 | 0.4440 |
| 32ch EEG + Bands Only | **0.3566** | 0.1839 | 0.9967 | 0.9967 |
| **Multimodal (EEG+TF-IDF)** | 0.3433 | 0.1761 | **0.9984** | **0.9984** |

### 08 — Subject-Wise Split, Leakage Prevention & Regression RMSE (`split_leakage_metrics.csv`, `regression_rmse_summary.csv`)
| สถานการณ์ | Val Acc | Test Acc | Precision | Recall | Macro F1 | K-Means Sil |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leaky (Full Fit + Dups) | 0.9850 | 0.9925 | 0.9926 | 0.9926 | 0.9925 | 0.3196 |
| Stratified Split (LogReg) | 0.9922 | 0.9844 | 0.9853 | 0.9844 | 0.9844 | **0.3591** |
| Stratified Split (RF) | 1.0000 | 0.9844 | 0.9853 | 0.9844 | 0.9844 | **0.3591** |
| **Subject-Wise Split (LogReg)** | **1.0000** | **0.9929** | **0.9931** | **0.9929** | **0.9929** | **0.3587** |

- **Ridge Regression RMSE** (ทำนายคะแนน SAM ต่อเนื่องจากสัญญาณ 32ch EEG + 5 bands เท่านั้น):
  - `valence`: Stratified RMSE = **1.0695**, Subject-Wise RMSE = **1.2256** (สังเกตว่า RMSE สูงขึ้นเล็กน้อยเมื่อทดสอบกับผู้ทดลองคนใหม่ที่ไม่เคยเห็น!)
  - `arousal`: Stratified RMSE = **1.0901**, Subject-Wise RMSE = **1.1621**

### 09 — File Formats Benchmark (`format_benchmark.csv`)
| รูปแบบ | ขนาด (KB) | Write (ms) | Read (ms) | Silhouette | Shape Match |
| --- | ---: | ---: | ---: | ---: | :---: |
| CSV | **243.28** | 17.35 | 7.85 | 0.1810 | True |
| TSV | **243.28** | 16.13 | 8.33 | 0.1810 | True |
| JSON | 695.04 | **5.47** | 18.55 | 0.1810 | True |
| JSONL | 528.78 | 8.08 | 20.13 | 0.1810 | True |
| SQLite | 328.00 | 32.98 | **7.74** | 0.1810 | True |

### 10 — Final Cleaned EEG Clustering Benchmark (`final_clustering_benchmark.csv`)
| อัลกอริทึม | กลุ่มที่พบ | Noise | Silhouette | DBI | CH Index | Accuracy | Precision | Recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **K-Means (k=4)** | 4 | 0 | 0.2132 | 1.7889 | 171.32 | **0.9984** | **0.9984** | **0.9984** | **0.9984** |
| Agglomerative (Ward) | 4 | 0 | 0.2122 | 1.7963 | 170.50 | 0.9938 | 0.9938 | 0.9938 | 0.9937 |
| DBSCAN (eps=5.2) | 2 | 67 | **0.2567** | **1.4155** | **190.91** | 0.4766 | 0.3308 | 0.4766 | 0.3598 |

- Distance Metric Benchmark (32ch EEG + 5 Bands): **Euclidean** Sil=`0.2095`, **Manhattan** Sil=`0.2101`, **Cosine** Sil=`0.3903`

---

## ขั้นตอนที่ 5: วิเคราะห์ อภิปรายผล ข้อจำกัด และการประยุกต์ใช้งานจริง

### 5.1 ข้อค้นพบหลัก
- **Scaling เป็นหัวใจสำคัญของ EEG:** ค่า `impedance_kohm` กลบสัญญาณ EEG (µV) เมื่อไม่ปรับสเกล ทำให้ Macro F1 เหลือเพียง `0.5539` แต่เมื่อใช้ `StandardScaler` ขึ้นไปเป็น **`1.0000`**
- **Feature Extraction และ Dimensionality Reduction ช่วยอย่างมาก:** จาก 37 มิติที่ทำให้เกิด Curse of Dimensionality (Sil=`0.2098`) เมื่อสกัดฟีเจอร์ทางประสาทวิทยาและเลือกด้วย MI Top-10 หรือ PCA 6 องค์ประกอบ ทำให้ Silhouette พุ่งเป็น **`0.4246–0.4980`** และ CH Index เพิ่มกว่า **4.6 เท่า** (`169.15 → 779.97`)
- **Cosine Distance เหมาะกับโปรไฟล์ EEG หลายช่อง:** ได้ Silhouette สูงกว่า Euclidean เกือบ 2 เท่า (`0.3903` vs `0.2095`) เพราะพิจารณาความสัมพันธ์เชิงสัดส่วนระหว่าง 32 ขั้วไฟฟ้า
- **Subject-Wise Split สะท้อนความเป็นจริงมากกว่า:** ในงานทำนาย `valence`/`arousal` ด้วย Ridge Regression ค่า RMSE สูงขึ้นเมื่อทดสอบกับผู้ทดลองคนใหม่ (`1.0695 → 1.2256` และ `1.0901 → 1.1621`) ยืนยันความสำคัญของการกัน Subject Leakage

### 5.2 ข้อจำกัด (Limitations)
- ชุดข้อมูลตัวอย่าง `eeg_emotion_deap.csv` สร้างด้วยรูปแบบจำลองเชิงสรีรวิทยาเพื่อให้ Pipeline ทำงานครบทุกกรณี **ในข้อมูล DEAP จริง (จาก Kaggle) สัญญาณจะมีสัญญาณรบกวนสูงกว่า มี Non-stationarity และ Inter-subject variability สูงมาก** จึงมักต้องเพิ่ม Bandpass Filter (4–45 Hz), Notch Filter (50/60 Hz), ICA ลบ EOG และ Baseline Correction ก่อนสกัดฟีเจอร์
- K-Means ต้องกำหนดค่า $k$ ล่วงหน้า ส่วน DBSCAN ไม่เหมาะกับข้อมูล 37 มิติโดยไม่ลดมิติก่อน

### 5.3 การประยุกต์ใช้งานจริง
- **Brain-Computer Interface (BCI) & Affective Computing:** ระบบตรวจจับความเครียด ความเหนื่อยล้าของผู้ขับขี่ หรือปรับเนื้อหาสื่อ/เกมตามอารมณ์ผู้ใช้แบบเรียลไทม์
- **สุขภาพจิตและ Neuromarketing:** วิเคราะห์การตอบสนองเชิงอารมณ์ (`valence`/`arousal`) ต่อสื่อโฆษณา ดนตรี หรือการบำบัด
- **การขยายสู่ข้อมูลเซนเซอร์อนุกรมเวลา:** รูปแบบ Pipeline และ `eeg_data_loader.py` สามารถปรับไปใช้กับ ECG, EMG, GSR และข้อมูล IoT หลายช่องสัญญาณได้ทันที

---

## ขั้นตอนที่ 6: การติดตั้ง การรันโปรแกรม การใช้ไฟล์ Kaggle จริง และคำสั่ง Git

### 6.1 ติดตั้งและรันโปรแกรม
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```
สามารถรันเฉพาะโมดูลใดก็ได้จากไดเรกทอรีใดก็ได้ เช่น `python 05-feature-engineering-selection/main.py` หรือ `python 10-data-cleaning/main.py`

### 6.2 การสลับไปใช้ไฟล์จริงจาก Kaggle (`samnikolas/eeg-dataset`)
1. หากมีไฟล์ feature รวม ให้วางชื่อ `features_raw.csv` ไว้ที่รากโปรเจกต์ `load_data.py` ของทั้ง 10 โมดูลจะโหลดให้อัตโนมัติ
2. หากมีไฟล์ดิบแบบ **channel-by-time CSV** และ **label CSV แยกต่างหาก** สามารถเรียกใช้ฟังก์ชันจาก `eeg_data_loader.py`:
   ```python
   import pandas as pd
   from eeg_data_loader import load_channel_time_file, merge_labels_file

   row = load_channel_time_file("S01G1AllChannels.csv", sampling_rate_hz=128.0)
   df = merge_labels_file(pd.DataFrame([row]), "labels.csv")
   ```

### 6.3 คำสั่ง Git สำหรับ Repository `Machine-Learning` (หรือ Repo แยก)
```powershell
git init
git add .
git commit -m "Update ML-02-Data-Preprocessing for DEAP 32-channel EEG emotion classification"
git branch -M main
git remote add origin https://github.com/nattapum21/Machine-Learning.git
git push -u origin main
```

---

## สรุปผล
โปรเจกต์ `ML-02-Data-Preprocessing` ปรับโครงสร้างและเนื้อหาทั้งหมดสู่โดเมน **DEAP 32-Channel EEG Emotion Classification** เรียบร้อยแล้ว ผ่านการทดสอบครบ **`10/10` โมดูล** (~29.3 วินาที) พร้อมไฟล์ตารางสรุป (`.csv`) และกราฟวิเคราะห์ (`.png`) ครบทุกโมดูลในโฟลเดอร์ `outputs/` และตัวโหลดรองรับทั้งไฟล์ Kaggle DEAP จริงและข้อมูลสังเคราะห์อัตโนมัติ
