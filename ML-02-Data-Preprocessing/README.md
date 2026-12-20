# ML-02-Data-Preprocessing

โปรเจกต์สาธิตกระบวนการ **การเตรียมข้อมูล (Data Preprocessing)** และ **การจัดกลุ่มข้อมูล (Clustering)** จำนวน 10 โมดูล โดยอ้างอิงแนวคิดจากชุดข้อมูล **EEG Emotion Classification / DEAP Dataset** บน Kaggle ([samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)) ร่วมกับข้อมูลเชิงตารางด้านประชากรศาสตร์ (`age_gender.csv`)

> **หมายเหตุเกี่ยวกับชุดข้อมูล:** ไฟล์ `age_gender.csv` (600 แถว × 26 คอลัมน์) เป็นข้อมูลตัวอย่างสังเคราะห์ที่สร้างขึ้นให้สอดคล้องกับแนวคิด DEAP EEG (32 ผู้เข้าร่วมทดลอง `S01–S32`, สัญญาณขั้วไฟฟ้า `Fp1, F3, C3, P3, O1, F4, C4, P4`, พลังงานคลื่นสมอง `alpha/beta/theta/gamma`, ค่าอารมณ์ `valence/arousal/dominance`, `reaction_time_ms`, ข้อความบันทึก `notes` และป้ายอารมณ์ 4 กลุ่ม: `Excited`, `Calm`, `Stressed`, `Sad`) พร้อมใส่ข้อบกพร่องจริง เช่น ค่าว่าง (330 ช่อง), แถวซ้ำ (24 แถว), ค่าผิดปกติ (Outliers/Artifacts) และรูปแบบข้อความที่ไม่สม่ำเสมอ เพื่อให้ทุกโมดูล (`01`–`10`) รันได้ทันทีโดยไม่ต้องดาวน์โหลดไฟล์ขนาดใหญ่

---

## โครงสร้างโปรเจกต์

```text
ML-02-Data-Preprocessing/
├── README.md                           # เอกสารอธิบายครบทั้ง 6 ขั้นตอน (ภาษาไทย)
├── requirements.txt                    # รายการไลบรารีที่จำเป็น
├── .gitignore                          # ข้ามไฟล์แคช, .venv และไฟล์ข้อมูลดิบขนาดใหญ่
├── age_gender.csv                      # ชุดข้อมูลหลัก (demographic + DEAP-inspired EEG)
├── main.py                             # สคริปต์หลักสำหรับรันทั้ง 10 โมดูลด้วย subprocess
├── 01-missing-data/                    # การจัดการค่าว่าง (Drop, Mean, Median, Zero, KNN)
├── 02-duplicate-noise-outliers/        # แถวซ้ำ, สัญญาณรบกวน, Outliers และ Distance Metrics
├── 03-scaling-normalization/           # การปรับสเกลข้อมูล และการเลือกค่า k (Elbow/Silhouette)
├── 04-encoding-categorical/            # การแปลงตัวแปรหมวดหมู่ (One-Hot, Ordinal, Label)
├── 05-feature-engineering-selection/   # การสร้างฟีเจอร์ EEG, Mutual Info และ PCA
├── 06-data-transformation/             # การลดความเบ้ (Log1p, Sqrt, Yeo-Johnson, Quantile)
├── 07-unstructured-data/               # การจัดการข้อความด้วย TF-IDF, SVD และ Cosine Similarity
├── 08-train-val-test-split-leakage/    # การแบ่งข้อมูล, Subject-wise Split และ Data Leakage
├── 09-reading-file-formats/            # เปรียบเทียบ CSV, TSV, JSON, JSONL และ SQLite
└── 10-data-cleaning/                   # Pipeline ทำความสะอาดข้อมูลครบวงจร + เปรียบเทียบอัลกอริทึม
```

แต่ละโมดูลมีโครงสร้างภายในเหมือนกันคือ `load_data.py` (อ้างอิงพาธด้วย `pathlib.Path(__file__).resolve().parent.parent / "age_gender.csv"` เพื่อรองรับการรันจากทุกไดเรกทอรี), `plot_result.py`, `main.py` และโฟลเดอร์ `outputs/`

---

## ขั้นตอนที่ 1: หลักการ Clustering, การวัดระยะห่าง และปัจจัยที่มีผล

**Clustering (การจัดกลุ่มแบบไม่มีผู้สอน / Unsupervised Learning)** คือการจัดกลุ่มข้อมูลที่มีลักษณะคล้ายกันให้อยู่กลุ่มเดียวกัน และแยกข้อมูลที่ต่างกันออกจากกัน

### 1.1 ตัววัดความคล้ายคลึง/ระยะห่าง (Distance / Similarity Metrics)
- **Euclidean Distance (L2):** $d(\mathbf{x}, \mathbf{y}) = \sqrt{\sum_{i=1}^{n}(x_i - y_i)^2}$ — เหมาะกับข้อมูลต่อเนื่องที่ปรับสเกลแล้ว และกลุ่มข้อมูลทรงกลม (Spherical) แต่ไวต่อ Outliers และความต่างของหน่วยวัด
- **Manhattan Distance (L1):** $d(\mathbf{x}, \mathbf{y}) = \sum_{i=1}^{n}|x_i - y_i|$ — ทนทานต่อค่าผิดปกติในบางมิติได้ดีกว่า Euclidean
- **Cosine Distance / Similarity:** $1 - \frac{\mathbf{x}\cdot\mathbf{y}}{\|\mathbf{x}\|\|\mathbf{y}\|}$ — วัดจากมุมระหว่างเวกเตอร์ เหมาะมากกับข้อมูลมิติสูงหรือข้อความ TF-IDF ที่ขนาดเวกเตอร์ไม่เท่ากัน

### 1.2 ปัจจัยสำคัญที่ส่งผลต่อผลลัพธ์ Clustering
1. **Feature Scaling:** ฟีเจอร์ที่มีสเกลใหญ่ (เช่น `reaction_time_ms` ระดับ 500–9,000 ms) จะกลบฟีเจอร์สเกลเล็ก (เช่น `valence` 1–9) ในระยะทางแบบ Euclidean
2. **Outliers และ Noise:** สัญญาณรบกวนเช่น eye-blink/EMG artifact ใน EEG ทำให้จุดศูนย์กลาง (Centroid) ของ K-Means เคลื่อนที่ผิดเพี้ยน
3. **จำนวนกลุ่ม ($k$):** เลือกค่า $k$ น้อยหรือมากเกินไปทำให้กลุ่มรวมกันหรือแตกย่อยเกินจริง (ตรวจสอบได้จาก Elbow Method และ Silhouette Score)
4. **ความหนาแน่นและรูปทรงกลุ่ม (Density & Noise):** อัลกอริทึมเชิงจุดศูนย์กลาง (K-Means) สมมติกลุ่มเป็นทรงกลม ส่วน DBSCAN แยกกลุ่มตามความหนาแน่นและคัดจุด Noise ออกได้ (`label = -1`)

---

## ขั้นตอนที่ 2: การเตรียมชุดข้อมูล (Data Preparation)

กระบวนการเตรียมข้อมูลแบ่งออกเป็นโมดูล `01`–`10` ดังนี้:
1. **จัดการค่าว่าง (`01-missing-data`):** เปรียบเทียบ Drop Rows, Mean, Median, Zero Fill และ `KNNImputer(n_neighbors=5)`
2. **ลบข้อมูลซ้ำและจัดการ Outliers (`02-duplicate-noise-outliers`):** ตรวจจับแถวซ้ำ (24 แถว), ค่า `age` ที่เป็นไปไม่ได้ (`<10` หรือ `>100` จำนวน 8 แถว) และเปรียบเทียบ Z-score, IQR (`1.5×IQR` Clipping) และ Isolation Forest
3. **ปรับสเกลข้อมูล (`03-scaling-normalization`):** เปรียบเทียบ Unscaled, `StandardScaler`, `MinMaxScaler`, `RobustScaler` และ `L2 Normalizer`
4. **แปลงตัวแปรหมวดหมู่ (`04-encoding-categorical`):** ปรับรูปแบบข้อความให้เป็นมาตรฐาน (`male`/`M`/`Male ` → `Male`) แล้วใช้ `OneHotEncoder` สำหรับ Nominal, `OrdinalEncoder` สำหรับ `education_level` และ `LabelEncoder` สำหรับเป้าหมาย `emotion_label`
5. **สร้างและคัดเลือกฟีเจอร์ (`05-feature-engineering-selection`):** สร้างฟีเจอร์ด้านประสาทวิทยา EEG เช่น `frontal_asymmetry (F4-F3)`, `alpha_beta_ratio`, `theta_beta_ratio`, `eeg_mean_amp`, `valence_arousal_product` แล้วคัดด้วย Mutual Information และ PCA
6. **แปลงการแจกแจง (`06-data-transformation`):** ลดความเบ้ขวาของพลังงานคลื่นสมอง (`alpha/beta/theta/gamma_power`) และ `reaction_time_ms` ด้วย `log1p`, `sqrt`, `Yeo-Johnson` และ `QuantileTransformer`
7. **ข้อมูลไม่มีโครงสร้าง (`07-unstructured-data`):** ทำความสะอาดข้อความ `notes`, แปลงเป็น TF-IDF (unigram/bigram), ลดมิติด้วย TruncatedSVD และเทียบ Cosine vs Euclidean
8. **แบ่งชุดข้อมูลและป้องกัน Data Leakage (`08-train-val-test-split-leakage`):** เปรียบเทียบการ Fit Preprocessing ทั้งชุดก่อนแบ่ง (Leaky) กับการใช้ `Pipeline` ใน Stratified 60/20/20 Split และ **Subject-wise Split (`GroupShuffleSplit` ตาม `subject_id`)**
9. **รูปแบบไฟล์ (`09-reading-file-formats`):** ทดสอบบันทึก/อ่าน CSV, TSV, JSON, JSONL และ SQLite พร้อมตรวจความสอดคล้องของผล Clustering
10. **Pipeline ทำความสะอาดครบวงจร (`10-data-cleaning`):** รวมทุกขั้นตอนเพื่อสร้าง `cleaned_age_gender.csv` (576 แถว, 0 แถวซ้ำ, 0 ค่าว่าง)

---

## ขั้นตอนที่ 3: อัลกอริทึมที่เลือกใช้

- **K-Means Clustering (`k=4`):** อัลกอริทึมหลักใช้ประเมินผลกระทบของ Preprocessing ทุกโมดูล
- **Agglomerative Clustering (Ward / Average):** ใช้เปรียบเทียบประสิทธิภาพของ Distance Metrics (`Euclidean`, `Manhattan`, `Cosine`) ในโมดูล `02` และ `10`
- **DBSCAN (`eps=2.9, min_samples=6`):** ใช้เปรียบเทียบการจัดกลุ่มตามความหนาแน่นและการคัดกรองจุด Noise ในโมดูล `10`
- **Supervised Baselines (สำหรับประเมินเชิงเปรียบเทียบ):** `LogisticRegression`, `RandomForestClassifier` และ `Ridge` (ทำนายค่า `valence` ต่อเนื่อง) ในโมดูล `04` และ `08`

---

## ขั้นตอนที่ 4: ผลการทดลองและตัวชี้วัดประสิทธิภาพ

ตัวชี้วัดที่ใช้:
- **Unsupervised (Clustering):** `Silhouette Score` (ยิ่งสูงยิ่งดี, -1 ถึง 1), `Davies-Bouldin Index (DBI)` (ยิ่งต่ำยิ่งดี), `Calinski-Harabasz Index (CH)` (ยิ่งสูงยิ่งดี)
- **เทียบกับป้ายกำกับจริง (Ground-Truth):** `Accuracy`, `Precision`, `Recall`, `Macro F1-score` และ `RMSE` (งานถดถอยทำนาย `valence`)

### สรุปผลการทดลองสำคัญจากทั้ง 10 โมดูล

#### 01 — Missing Data (`imputation_clustering_metrics.csv`)
| กลยุทธ์ | แถวที่ใช้ | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drop Rows | 395 | 0.4001 | 1.1089 | 139.04 | 0.9848 | 0.9852 |
| Mean Impute | 600 | 0.3755 | 1.1590 | 191.46 | 0.9833 | 0.9833 |
| Median Impute | 600 | 0.3774 | 1.1748 | 190.81 | 0.9833 | 0.9833 |
| Zero Fill | 600 | 0.3537 | 1.2542 | 176.50 | 0.9817 | 0.9816 |
| **KNN Impute (k=5)** | **600** | **0.4017** | **1.1219** | **204.98** | **0.9833** | **0.9833** |

#### 02 — Duplicate, Noise & Outliers (`denoising_clustering_metrics.csv`, `distance_metrics_comparison.csv`)
| ขั้นตอน | แถว | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw (มีซ้ำ & Outliers) | 600 | 0.3774 | 1.1748 | 190.81 | 0.9833 | 0.9833 |
| Deduplicated | 576 | 0.3772 | 1.1784 | 181.50 | 0.9826 | 0.9826 |
| **Dedup + IQR Clipped** | **576** | **0.3886** | **1.0705** | **384.49** | **0.9983** | **0.9983** |
| Dedup + IsolationForest Drop | 547 | 0.3903 | 1.1397 | 216.70 | 0.9872 | 0.9873 |

- Distance Metrics หลังทำความสะอาด: **Euclidean** (Sil=0.3607, DBI=0.9103), **Manhattan** (Sil=0.4336, CH=384.19), **Cosine** (Sil=0.6173, CH=375.73)

#### 03 — Scaling & Normalization (`scaling_comparison_metrics.csv`)
| วิธีปรับสเกล | Inertia | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unscaled | 6,171,740.40 | 0.5452 | 0.5387 | 2,140.69 | 0.4878 | **0.4196** |
| **StandardScaler** | 3,055.12 | 0.3886 | 1.0705 | 384.49 | **0.9983** | **0.9983** |
| **MinMaxScaler** | 161.39 | 0.3759 | 1.1154 | 367.76 | **1.0000** | **1.0000** |
| RobustScaler | 1,521.73 | 0.3416 | 1.2325 | 329.88 | 0.9983 | 0.9983 |
| L2 Normalizer | 0.53 | 0.4116 | 0.8771 | 446.58 | 0.9462 | 0.9470 |

> **ข้อสังเกตสำคัญ:** แบบ Unscaled มีค่า Silhouette สูงหลอกตา (0.5452) เพราะคอลัมน์ `reaction_time_ms` มีสเกลใหญ่กว่าคอลัมน์อื่นหลายร้อยเท่า ทำให้ K-Means แบ่งกลุ่มตามเวลาตอบสนองแทนอารมณ์ ส่งผลให้ Macro F1 เหลือเพียง **0.4196** ในขณะที่เมื่อใช้ `StandardScaler` จุดสูงสุดของ Silhouette อยู่ที่ **`k = 4` (0.3886)** และ Macro F1 พุ่งขึ้นเป็น **0.9983**

#### 04 — Categorical Encoding (`encoding_metrics.csv`)
| ชุดฟีเจอร์ | จำนวนฟีเจอร์ | K-Means Sil | DBI | LogReg Accuracy | LogReg Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numeric Only | 17 | **0.3359** | **1.3246** | 0.9861 | 0.9861 |
| Numeric + Ordinal All | 22 | 0.2168 | 1.8451 | 0.9861 | 0.9861 |
| Numeric + OHE/Ordinal | 33 | 0.1282 | 2.5894 | 0.9861 | 0.9861 |

#### 05 — Feature Engineering & Selection (`selection_clustering_metrics.csv`)
| ชุดฟีเจอร์ | จำนวนฟีเจอร์ | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw Features | 17 | 0.3547 | 1.1739 | 323.53 | 0.9983 | 0.9983 |
| Raw + Engineered | 25 | 0.3447 | 1.1829 | 286.78 | 1.0000 | 1.0000 |
| **Top-8 MI Selected** | **8** | **0.5959** | **0.5982** | **1,017.85** | **0.9948** | **0.9948** |
| **PCA (5 Components)** | **5** | **0.5126** | **0.7633** | **645.15** | **1.0000** | **1.0000** |

ฟีเจอร์ที่สร้างขึ้นเองและติด Top-5 Mutual Information ได้แก่ `eeg_mean_amp` (MI=0.9817) และ `valence_arousal_product` (MI=0.7618)

#### 06 — Data Transformation (`skewness_comparison.csv`, `transformation_clustering_metrics.csv`)
- ค่าเฉลี่ยความเบ้ (Skewness) ลดลงชัดเจน เช่น `alpha_power`: `5.6538 → 0.4887 (Log1p) → 0.0148 (Yeo-Johnson) → -0.0096 (Quantile)` และ `reaction_time_ms`: `5.7364 → 1.3339 (Log1p) → -0.0552 (Yeo-Johnson)`
- ดัชนี CH Index เพิ่มจาก **181.50 (Raw)** เป็น **228.58 (Log1p)** และ **236.30 (Yeo-Johnson)**

#### 07 — Unstructured Data (`unstructured_metrics.csv`)
| Representation | Sil (Cosine) | Sil (Euclidean) | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF Only | 0.3246 | 0.2901 | 0.4557 | 0.3677 |
| EEG Numeric Only | **0.6476** | **0.3875** | 0.9801 | 0.9800 |
| **Combined (EEG + TF-IDF)** | 0.3904 | 0.2354 | **0.9873** | **0.9873** |

#### 08 — Train/Val/Test Split & Data Leakage (`split_leakage_metrics.csv`, `regression_rmse_summary.csv`)
| สถานการณ์ | Val Acc | Test Acc | Test Macro F1 | K-Means Test Sil |
| --- | ---: | ---: | ---: | ---: |
| Leaky (Full Fit + Dups) | **0.9917** | 0.9667 | 0.9667 | 0.3031 |
| Stratified Split (LogReg) | 0.9652 | 0.9655 | 0.9650 | 0.3402 |
| Stratified Split (RF) | 1.0000 | 0.9741 | 0.9743 | 0.3402 |
| Subject-Wise Split (LogReg) | 0.9722 | **0.9841** | **0.9850** | **0.3673** |

- ผล Regression ทำนายค่า `valence` ด้วย `Ridge(alpha=1.0)`: Stratified Split RMSE = **1.1669**, Subject-Wise Split RMSE = **1.1440**

#### 09 — File Formats Benchmark (`format_benchmark.csv`)
| รูปแบบ | ขนาด (KB) | Write (ms) | Read (ms) | Silhouette | Shape Match |
| --- | ---: | ---: | ---: | ---: | :---: |
| CSV | **123.53** | 7.10 | 9.36 | 0.3873 | True |
| TSV | **123.53** | 7.86 | 7.98 | 0.3873 | True |
| JSON | 378.09 | **3.35** | 15.49 | 0.3873 | True |
| JSONL | 301.59 | 5.73 | 13.04 | 0.3873 | True |
| SQLite | 164.00 | 35.03 | **4.63** | 0.3873 | True |

#### 10 — Final Cleaned Pipeline Benchmark (`final_clustering_benchmark.csv`, `distance_metric_benchmark.csv`)
| อัลกอริทึม | กลุ่มที่พบ | Noise | Silhouette | DBI | CH Index | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **K-Means (k=4)** | 4 | 0 | **0.3940** | 1.0582 | **405.85** | **1.0000** | **1.0000** |
| Agglomerative (Ward) | 4 | 0 | 0.3924 | 1.0631 | 401.86 | 0.9965 | 0.9965 |
| DBSCAN (eps=2.9) | 2 | 13 | 0.3336 | **1.0537** | 279.29 | 0.5035 | 0.3928 |

กราฟและตารางทั้งหมดถูกบันทึกอัตโนมัติในโฟลเดอร์ `outputs/` ของแต่ละโมดูล (เช่น `scaling_metrics_and_elbow.png`, `correlation_heatmap.png`, `confusion_matrix_test.png`, `final_cluster_comparison.png`)

---

## ขั้นตอนที่ 5: วิเคราะห์และอภิปรายผลการทดลอง

1. **ประสิทธิภาพของโมเดลหลังเตรียมข้อมูล:**
   - การปรับสเกล (`StandardScaler`/`MinMaxScaler`) เป็นปัจจัยที่มีผลสูงสุดต่อความถูกต้องของ K-Means (Macro F1 เพิ่มจาก `0.4196` → `0.9983–1.0000`)
   - การลดมิติและคัดเลือกฟีเจอร์ (Top-8 Mutual Information / PCA 5 องค์ประกอบ) ช่วยลดสัญญาณรบกวน ทำให้ Silhouette พุ่งจาก `0.3547` เป็น `0.5959` และ CH Index เพิ่มกว่า 3 เท่า (`323.53` → `1,017.85`)
   - การจัดการแถวซ้ำและ Clipping Outliers ด้วย IQR ทำให้ความเสถียรของกลุ่มดีขึ้นอย่างเห็นได้ชัดโดยไม่เสียจำนวนข้อมูล (`CH`: `190.81` → `384.49`)
   - การเพิ่มตัวแปรหมวดหมู่ที่ไม่สัมพันธ์กับอารมณ์ด้วย One-Hot Encoding ทำให้มิติสูงขึ้นและ Silhouette ลดลง (`0.3359` → `0.1282`) สะท้อนปัญหา *Curse of Dimensionality* ใน Clustering
   - การผสานฟีเจอร์ข้อความ `notes` (TF-IDF) กับ EEG ช่วยยกระดับ Macro F1 จาก `0.9800` เป็น `0.9873` และ Cosine Similarity แสดงผลดีที่สุดกับข้อมูลทิศทาง/ความสัมพันธ์เชิงสัดส่วน

2. **ข้อจำกัดของวิธีการ:**
   - ข้อมูลในโปรเจกต์เป็นข้อมูลสังเคราะห์แบบมีโครงสร้างชัดเจน (เพื่อการเรียนรู้และทดสอบ Pipeline) ในข้อมูล EEG จริง (เช่น DEAP ดิบ) จะมีสัญญาณรบกวนสูงกว่ามาก ความแปรปรวนระหว่างบุคคล (Inter-subject variability) สูง และอาจแยกกลุ่มได้ยากกว่านี้
   - K-Means ต้องกำหนดค่า `k` ล่วงหน้า และทำงานไม่ดีกับกลุ่มที่รูปร่างไม่เป็นทรงกลม ส่วน DBSCAN อ่อนไหวต่อการเลือกพารามิเตอร์ `eps` และ `min_samples` ในมิติสูง

3. **การประยุกต์ใช้งานจริง (ทั้งด้านสัญญาณสรีรวิทยา/EEG และข้อมูลเชิงตาราง):**
   - **ด้าน EEG / BCI (Brain-Computer Interface):** การตรวจจับและ Clip Artifact, การปรับสเกลรายบุคคล/ภายใน Pipeline และการแบ่งข้อมูลแบบ **Subject-wise Split** สำคัญมากเพื่อป้องกันไม่ให้โมเดลจำลักษณะเฉพาะของผู้ทดลองแทนสภาวะอารมณ์จริง
   - **ด้านข้อมูลเชิงตาราง (Healthcare / IoT / Analytics):** Pipeline นี้สามารถนำไปใช้กับข้อมูลเซนเซอร์, ข้อมูลผู้ป่วย และข้อมูลลูกค้าได้โดยตรง โดยปรับเพียงรายการฟีเจอร์ใน `load_data.py`

---

## ขั้นตอนที่ 6: การติดตั้ง การรันโปรแกรม และคำสั่ง Git

### 6.1 การติดตั้งไลบรารี
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 6.2 การรันโปรแกรม
- รันครบทั้ง 10 โมดูลเรียงตามลำดับ:
  ```powershell
  python main.py
  ```
- หรือรันเฉพาะโมดูลที่ต้องการ (รันจากโฟลเดอร์ใดก็ได้):
  ```powershell
  python 01-missing-data/main.py
  python 10-data-cleaning/main.py
  ```

### 6.3 การใช้งานชุดข้อมูล DEAP จริงจาก Kaggle
หากต้องการนำไฟล์จริงจาก Kaggle (`samnikolas/eeg-dataset`) มาทดลอง ให้ดาวน์โหลดไฟล์ CSV ไว้ในโปรเจกต์ (ไฟล์ขนาดใหญ่ถูกตั้งค่าใน `.gitignore` แล้ว) และปรับรายชื่อคอลัมน์ใน `load_data.py` ของแต่ละโมดูลให้ตรงกับ 32 ช่องสัญญาณ EEG (`Fp1, AF3, F3, ..., Pz`)

### 6.4 คำสั่ง Git สำหรับอัปโหลดขึ้น GitHub (`ML-02-Data-Preprocessing`)
```bash
git init
git add .
git commit -m "Initial commit: ML-02-Data-Preprocessing 10 modules and Thai README"
git branch -M main
git remote add origin https://github.com/<USERNAME>/ML-02-Data-Preprocessing.git
git push -u origin main
```
*(เปลี่ยน `<USERNAME>` เป็นชื่อบัญชี GitHub ของคุณ และสร้าง Repository ชื่อ `ML-02-Data-Preprocessing` บน GitHub ก่อนรันคำสั่ง `git push`)*

---

## สรุปผลการดำเนินงาน
โปรเจกต์ `ML-02-Data-Preprocessing` พัฒนาและทดสอบครบทั้ง 10 โมดูล (ผ่านทั้งหมด `10/10` โมดูล ใช้เวลารวม ~29.6 วินาที) พร้อมไฟล์ตารางสรุป (`.csv`) และกราฟวิเคราะห์ (`.png`) ครบทุกโมดูล ทำให้สามารถศึกษาผลกระทบของเทคนิคการเตรียมข้อมูลแต่ละขั้นตอนต่อ Clustering และการเรียนรู้ของเครื่องได้อย่างเป็นระบบ
