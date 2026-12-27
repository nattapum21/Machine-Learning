# ML-02-EEG-Feature-Extraction

โปรเจกต์สาธิตกระบวนการ **การเตรียมข้อมูล (Data Preprocessing)**, **การสกัดคุณลักษณะสัญญาณคลื่นไฟฟ้าสมอง (EEG Feature Extraction)** และ **การจัดกลุ่ม/จำแนกอารมณ์ (Clustering & Emotion Classification)** ครบทั้ง 10 โมดูล โดยมุ่งเน้นชุดข้อมูล **EEG Emotion Classification (DEAP-based)** จาก Kaggle: [https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data](https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data)

---

## Dataset Overview & Source

- **แหล่งที่มา (Source):** [Kaggle — EEG Dataset (`samnikolas/eeg-dataset/data`)](https://www.kaggle.com/datasets/samnikolas/eeg-dataset/data) ซึ่งดัดแปลงจากชุดข้อมูลมาตรฐาน **DEAP (Database for Emotion Analysis using Physiological Signals)**
- **บริบทการทดลอง:** บันทึกสัญญาณคลื่นไฟฟ้าสมอง (EEG) จำนวน **32 ช่องสัญญาณ** ตามมาตรฐานสากล 10–20 จากผู้เข้าร่วมทดลอง **32 คน (`S01–S32`)** ขณะรับชมมิวสิกวิดีโอ **40 การทดลอง (40 music-video trials)** ที่ความถี่สุ่มสัญญาณ **128 Hz** (หนึ่ง trial มีประมาณ **8,064 จุดเวลา** = 63 วินาที รวมช่วง baseline) พร้อมคะแนนประเมินอารมณ์ตนเอง (**Self-Assessment Manikin: SAM 1–9**) ได้แก่ **`arousal`**, **`valence`**, **`dominance`** (และ `liking`)
- **การแบ่งกลุ่มอารมณ์ (Russell's Circumplex Model):** แบ่งออกเป็น 4 กลุ่ม (Quadrants) ที่จุดตัด `valence = 5.0` และ `arousal = 5.0`:
  - **`HVHA`** (High Valence, High Arousal): ตื่นเต้น / มีความสุข
  - **`HVLA`** (High Valence, Low Arousal): สงบ / ผ่อนคลาย
  - **`LVHA`** (Low Valence, High Arousal): เครียด / โกรธ
  - **`LVLA`** (Low Valence, Low Arousal): เศร้า / อ่อนล้า

---

## Data Structure & File Layout

### 1. โครงสร้างชุดข้อมูล Kaggle DEAP จริง
ชุดข้อมูล EEG (DEAP-based) บน Kaggle ถูกจัดระเบียบเพื่อให้ง่ายต่อการนำไปทำ Machine Learning ดังนี้:
- **ไฟล์ป้ายกำกับแยกต่างหาก (Separate Label Files):** เก็บคะแนนประเมินอารมณ์ตนเองแยกออกจากสัญญาณ EEG เช่น `arousal`, `valence`, `dominance` (และ `liking`) สำหรับแต่ละ trial และผู้ทดลอง
- **ไฟล์ข้อมูลแยกตามช่องสัญญาณ/trial (Separate Per-Channel Data Files):** เก็บสัญญาณ EEG ในรูปแบบตารางเมทริกซ์ที่ **แต่ละแถว (Rows) แทนช่องสัญญาณ EEG (`Fp1, AF3, F3, ..., Pz`)** และ **แต่ละคอลัมน์ (Columns) แทนจุดเวลา (Time Samples)** ต่อ 1 การทดลอง (Trial) และต่อผู้เข้าร่วมทดลอง (Subject)
- **ไฟล์ตารางรวม (`features_raw.csv`):** ในบางเวอร์ชันของ Kaggle `/data` จะมีไฟล์ `features_raw.csv` ที่จัดเก็บ **แถว = จุดเวลา (Time Steps)** และ **คอลัมน์ = 32 ช่องสัญญาณ EEG** (อาจมีคอลัมน์ `Unnamed:*` ติดมาด้วย ซึ่งตัวโหลดจะตัดออกให้อัตโนมัติ)

### 2. ตาราง 32 ช่องสัญญาณ EEG มาตรฐาน 10–20

| บริเวณสมอง | ขั้วไฟฟ้า (EEG Channels) | บทบาทต่ออารมณ์และสัญญาณรบกวน |
| --- | --- | --- |
| **Frontal** (หน้าผาก) | `Fp1, Fp2, AF3, AF4, F3, F4, F7, F8, Fz` | ตัวชี้วัด Frontal Alpha Asymmetry (`valence`) และไวต่อ **EOG** (กระพริบตา) |
| **Central** (กลางศีรษะ) | `FC5, FC1, C3, Cz, C4, FC2, FC6` | Motor cortex และการตื่นตัว (`arousal`) |
| **Temporal** (ขมับ) | `T7, T8` | การประมวลผลเสียง และไวต่อ **EMG** (กล้ามเนื้อขากรรไกร) |
| **Parietal** (กระหม่อม) | `CP5, CP1, P3, P7, Pz, P4, P8, CP2, CP6` | ความสนใจและการประเมินสิ่งเร้าอารมณ์ |
| **Occipital** (ท้ายทอย) | `PO3, O1, Oz, O2, PO4` | คลื่น **Alpha** เด่นชัดเมื่อสงบ/ผ่อนคลาย (`HVLA`) |

### 3. การจัดการไฟล์ในเครื่องและการ Fallback (`eeg_data_loader.py`)
ไฟล์ [`eeg_data_loader.py`](./eeg_data_loader.py) รองรับทั้งไฟล์ Kaggle จริงและข้อมูลตัวอย่างสังเคราะห์อย่างปลอดภัย:
- **`load_channel_time_file(channel_csv_path, sampling_rate_hz=128.0)`:** อ่านไฟล์ CSV แบบ **แถว = ช่องสัญญาณ EEG, คอลัมน์ = จุดเวลา** (เติมค่าว่างตามแถวด้วยค่ามัธยฐาน, รองรับทั้งแบบมี/ไม่มีคอลัมน์ชื่อช่อง) แล้วคำนวณค่าเฉลี่ยต่อช่องสัญญาณร่วมกับพลังงานคลื่นความถี่ FFT (**`delta`, `theta`, `alpha`, `beta`, `gamma`**)
- **`merge_labels_file(features_df, labels_csv_path)`:** นำไฟล์ป้ายกำกับแยกต่างหาก (`valence`, `arousal`, `dominance`, `liking`) มารวมกับตารางฟีเจอร์ EEG (จับคู่ด้วย `subject_id` + `trial_id` หากมี หรือรวมตามลำดับแถว) พร้อมสร้างป้ายกลุ่ม `emotion_label` (`HVHA`, `HVLA`, `LVHA`, `LVLA`) อัตโนมัติ
- **`load_features_raw_csv(csv_path, window_size=128, step=128)`:** อ่านไฟล์ `features_raw.csv` (จุดเวลา × 32 ช่อง), ตัดคอลัมน์ `Unnamed:*`, เติมค่าว่างแบบ Linear Interpolation, และแบ่งเป็นหน้าต่าง epoch พร้อมสกัดพลังงานคลื่น FFT
- **`load_kaggle_eeg_directory(data_dir)`:** สแกนโฟลเดอร์ที่แตกไฟล์ `.zip` จาก Kaggle เพื่อตรวจจับ `features_raw.csv` หรือไฟล์ channel×time ทั้งหมด และรวมกับไฟล์ label CSV อัตโนมัติ
- **`ensure_dataset(repo_root)`:** เมื่อรัน `python main.py` จะตรวจหา `features_raw.csv` ที่รากโปรเจกต์ก่อน หากไม่พบไฟล์ Kaggle จริง จะใช้หรือสร้างไฟล์ตัวอย่างสังเคราะห์ [`eeg_emotion_deap.csv`](./eeg_emotion_deap.csv) (`664 แถว × 52 คอลัมน์`: 32 ผู้ทดลอง, trial IDs จาก 40 การทดลอง, 24 epoch ซ้ำ, 420 ค่าว่าง, EOG/EMG/impedance artifacts) ให้อัตโนมัติ เพื่อให้ทุกโมดูลทำงานจนจบโดยไม่เกิดข้อผิดพลาด
- **การป้องกันไฟล์ raw ขนาดใหญ่ใน Git (`.gitignore`):** ไฟล์ `.gitignore` ตั้งค่าข้ามโฟลเดอร์ `data_raw/`, ไฟล์ `*_raw.csv` (ครอบคลุม `features_raw.csv`), `*.bdf`, `*.mat`, `*.pkl`, `*.zip`, `*.tar.gz` และ `*.h5` รวมถึง `__pycache__/`, `.venv/` และ `*.pyc` เพื่อป้องกันการอัปโหลดไฟล์ข้อมูลดิบขนาดใหญ่ขึ้น GitHub โดยไม่ตั้งใจ

### 4. โครงสร้างโฟลเดอร์โปรเจกต์
```text
ML-02-Data-Preprocessing/
├── README.md                           # เอกสารหลัก (English headings + Thai explanations)
├── requirements.txt                    # pandas, numpy, scikit-learn, matplotlib, seaborn
├── .gitignore                          # ข้ามแคช, .venv และไฟล์ raw dataset ขนาดใหญ่
├── eeg_data_loader.py                  # โมดูลโหลดไฟล์ Kaggle DEAP จริง + ตัวสร้างข้อมูลสังเคราะห์
├── eeg_emotion_deap.csv                # ข้อมูลตัวอย่าง DEAP 32ch EEG (รันได้ทันที)
├── main.py                             # สคริปต์หลักเรียกทั้ง 10 โมดูลด้วย subprocess.run
├── 01-missing-data/
├── 02-duplicate-noise-outliers/
├── 03-scaling-normalization/
├── 04-encoding-categorical/
├── 05-feature-engineering-selection/
├── 06-data-transformation/
├── 07-unstructured-data/
├── 08-train-val-test-split-leakage/
├── 09-reading-file-formats/
└── 10-data-cleaning/
```
ทุกโมดูล (`01`–`10`) ประกอบด้วย `load_data.py` (อ้างอิงพาธด้วย `pathlib.Path(__file__).resolve().parent.parent` และตรวจหา `features_raw.csv` ก่อน `eeg_emotion_deap.csv`), `plot_result.py`, `main.py` และโฟลเดอร์ `outputs/`

---

## Preprocessing Pipeline (01-10)

### หลักการ Clustering, การวัดระยะห่าง และปัจจัยที่มีผล (Step 1)
การจัดกลุ่ม (Clustering) ใช้ตัววัดความคล้ายคลึง/ระยะห่าง 3 แบบหลัก ได้แก่ **Euclidean (L2)** (เหมาะกับข้อมูลต่อเนื่องที่ปรับสเกลแล้ว แต่อ่อนไหวต่อหน่วยวัดและ outliers), **Manhattan (L1)** (ทนทานต่อ spike ในบางขั้วไฟฟ้าได้ดีกว่า) และ **Cosine Similarity / Distance** (จับสัดส่วนข้าม 32 ช่องสัญญาณ EEG และข้อความ TF-IDF จึงทนทานต่อความแรงสัญญาณที่ต่างกันระหว่างผู้ทดลอง) โดยมีปัจจัยสำคัญ 4 ประการคือ (1) Feature Scaling, (2) Outliers/EOG-EMG Artifacts, (3) จำนวนกลุ่ม $k$ (DEAP มี 4 quadrants) และ (4) ความหนาแน่น/สัญญาณรบกวน

### ขั้นตอนการเตรียมข้อมูลทั้ง 10 โมดูล (Step 2)
1. **`01-missing-data`:** วิเคราะห์สัญญาณขั้วไฟฟ้าหลุด (สูงสุด ~5.3%) เปรียบเทียบ Drop Rows, Mean, Median, Zero Fill และ `KNNImputer(k=5)`
2. **`02-duplicate-noise-outliers`:** ตรวจพบ **24 epoch ซ้ำ**, **9 แถวอายุผิดปกติ**, **22 EOG spikes**, **12 EMG spikes** และเปรียบเทียบ Z-score, IQR Clipping (`1.5×IQR`) และ Isolation Forest (5%)
3. **`03-scaling-normalization`:** เปรียบเทียบ Unscaled, `StandardScaler`, `MinMaxScaler`, `RobustScaler`, `L2 Normalizer` และกราฟเลือกค่า $k=2..8$
4. **`04-encoding-categorical`:** ทำความสะอาดข้อความและเข้ารหัสด้วย `OneHotEncoder` (`gender, session, stimulus_genre, dominant_region`), `OrdinalEncoder` (`electrode_quality: Noisy < Fair < Good`) และ `LabelEncoder` (`emotion_label`) **โดยกันคอลัมน์ `valence/arousal/dominance/liking` ออกจากฟีเจอร์เพื่อป้องกัน Label Leakage**
5. **`05-feature-engineering-selection`:** สกัดฟีเจอร์ EEG 18 ตัว (`faa_f4_f3`, `faa_af4_af3`, `hemispheric_asym`, regional means, Differential Entropy proxy, `alpha_beta_ratio`, `theta_beta_ratio`, `gamma_alpha_ratio`, `engagement_index`, `total_band_power`, `eeg_spatial_rms`) แล้วคัดด้วย VarianceThreshold, Mutual Information และ PCA
6. **`06-data-transformation`:** ลดความเบ้ขวาของพลังงานคลื่น `delta/theta/alpha/beta/gamma_power` และ `impedance_kohm` ด้วย `log1p`, `sqrt`, `Yeo-Johnson` และ `Quantile (Normal)`
7. **`07-unstructured-data`:** ประมวลผลบันทึกการสังเกต `clinical_notes` ด้วย TF-IDF (1–2 gram) และ TruncatedSVD เทียบ Cosine vs Euclidean และ Multimodal Fusion
8. **`08-train-val-test-split-leakage`:** เปรียบเทียบ Leaky Split (fit ก่อนแบ่ง + แถวซ้ำ) กับ Stratified 60/20/20 Split และ **Subject-Wise Split (`GroupShuffleSplit` ตาม `subject_id`)** เพื่อป้องกันข้อมูลผู้ทดลองคนเดียวกันรั่วข้าม train/test
9. **`09-reading-file-formats`:** เปรียบเทียบขนาดไฟล์ เวลาเขียน/อ่าน และความสอดคล้องของ Silhouette บน CSV, TSV, JSON, JSONL และ SQLite
10. **`10-data-cleaning`:** รวมทุกขั้นตอนทำความสะอาด สร้าง `cleaned_eeg_emotion_deap.csv` (640 epochs, 0 แถวซ้ำ, 0 ค่าว่าง) พร้อมกราฟ Russell's Circumplex และ Benchmark อัลกอริทึม

### อัลกอริทึมที่เลือกใช้ (Step 3)
- **Clustering:** `K-Means (k=4)`, `Agglomerative Clustering (Ward / Average)`, `DBSCAN (eps=5.2, min_samples=6)`
- **Classification (EEG-only, ไม่มี affect leakage):** `LogisticRegression`, `RandomForestClassifier`
- **Regression (EEG-only):** `Ridge(alpha=1.0)` ทำนายคะแนนต่อเนื่อง `valence` และ `arousal` วัดด้วย **RMSE**

---

## Experimental Results & Evaluation

ตัวชี้วัดหลัก: `Silhouette Score` (สูง=ดี), `Davies-Bouldin Index (DBI)` (ต่ำ=ดี), `Calinski-Harabasz Index (CH)` (สูง=ดี), `Accuracy`, `Precision`, `Recall`, `Macro F1-score` และ `RMSE` (Step 4)

| โมดูล | วิธี/โมเดลที่เด่นที่สุด | ผลลัพธ์สำคัญ |
| --- | --- | --- |
| **`01-missing-data`** | `KNN Impute (k=5)` (664 rows) | Sil=`0.1822`, DBI=`1.9794`, CH=`136.04`, Macro F1=`0.9970` (รักษาครบทุกแถวเทียบ Drop Rows 428 rows) |
| **`02-duplicate-noise-outliers`** | `Dedup + IQR Clipped` (640 rows) | Sil เพิ่ม `0.1774 → 0.2058`, DBI ลด `2.0154 → 1.8244`, CH=`165.05`, Macro F1=`1.0000`; Cosine Sil=`0.3784` |
| **`03-scaling-normalization`** | `StandardScaler` / `MinMaxScaler` | Unscaled (โดน `impedance_kohm` กลบ) Macro F1=`0.5539` → StandardScaler=`1.0000`, MinMaxScaler Sil=`0.2110` |
| **`04-encoding-categorical`** | `EEG Numeric Only` (Clustering) / `OHE` (LogReg) | Sil สูงสุดที่ Numeric Only (`0.1708`) ลดเป็น `0.1406` เมื่อมิติเพิ่มเป็น 55; LogReg Macro F1=`0.9984` |
| **`05-feature-engineering-selection`** | `Top-10 MI` / `PCA (6)` | Top-7 MI เป็นฟีเจอร์ที่สกัดเองทั้งหมด (`occipital_mean` 0.9060); PCA(6) Sil=`0.4980`, CH=`779.97`, F1=`1.0000` |
| **`06-data-transformation`** | `Yeo-Johnson` / `Log1p` | ความเบ้ `delta_power` ลด `7.8083 → 0.0354`, `alpha_power` `5.9672 → 0.0209`; Sil=`0.1935`, CH=`143.41` |
| **`07-unstructured-data`** | `Multimodal (EEG+TF-IDF)` | TF-IDF Only F1=`0.4440` → EEG Only=`0.9967` → Multimodal=`0.9984` (EEG Cosine Sil=`0.3566`) |
| **`08-train-val-test-split-leakage`** | `Subject-Wise Split` | Classification F1=`0.9929`, Test Sil=`0.3587`; Ridge RMSE `valence`: `1.0695 → 1.2256`, `arousal`: `1.0901 → 1.1621` |
| **`09-reading-file-formats`** | `CSV/TSV` (เล็กสุด), `SQLite` (อ่านเร็วสุด) | CSV/TSV=`243.28 KB`, SQLite Read=`7.74 ms`, JSON Write=`5.47 ms`; ทุกฟอร์แมตได้ Sil=`0.1810` ตรงกัน |
| **`10-data-cleaning`** | `K-Means (k=4)` บนข้อมูลสะอาด | Sil=`0.2132`, DBI=`1.7889`, CH=`171.32`, Macro F1=`0.9984` (Agglomerative=`0.9937`, DBSCAN=`0.3598`/67 noise); Cosine Sil=`0.3903` |

ไฟล์ตารางสรุป (`.csv`) และกราฟวิเคราะห์ (`.png`) ทั้งหมดถูกบันทึกไว้ในโฟลเดอร์ `outputs/` ของแต่ละโมดูล เช่น `missing_heatmap.png`, `scaling_metrics_and_elbow.png`, `feature_selection_pca.png`, `confusion_matrix_test.png` และ `final_cluster_comparison.png`

---

## Discussion & Limitations

### การวิเคราะห์ผล (Step 5)
1. **การปรับสเกลสำคัญที่สุดต่อ K-Means:** เมื่อไม่ปรับสเกล ค่า `impedance_kohm` กลบสัญญาณ EEG (µV) จน Macro F1 เหลือ `0.5539` แต่เมื่อใช้ `StandardScaler` สามารถกู้คืนกลุ่มอารมณ์ได้ถึง `1.0000`
2. **การสกัดฟีเจอร์และลดมิติยกระดับคุณภาพกลุ่มชัดเจน:** ฟีเจอร์ EEG ที่สกัดเองติด Top-7 MI ทั้งหมด และการใช้ PCA (6 องค์ประกอบ) เพิ่ม Silhouette จาก `0.2098` → `0.4980` และ CH Index กว่า 4.6 เท่า
3. **Cosine Distance เหมาะกับโปรไฟล์หลายขั้วไฟฟ้า:** ได้ Silhouette `0.3903` สูงกว่า Euclidean (`0.2095`) เกือบ 2 เท่าเพราะพิจารณาความสัมพันธ์เชิงมุม/สัดส่วนระหว่าง 32 ขั้ว
4. **Subject-Wise Split สะท้อนการใช้งานจริง:** ค่า RMSE สูงขึ้นเมื่อทดสอบกับผู้ทดลองคนใหม่ (`valence`: `1.0695 → 1.2256`) ย้ำว่าต้องหลีกเลี่ยง Subject Leakage ในข้อมูลสรีรวิทยา

### ข้อจำกัด (Limitations)
- ไฟล์ตัวอย่าง `eeg_emotion_deap.csv` สร้างด้วยรูปแบบจำลองเพื่อให้ Pipeline ทดสอบได้ครบทุกกรณี **ในข้อมูล DEAP จริงจาก Kaggle จะมีสัญญาณรบกวน (noise), non-stationarity และความต่างระหว่างบุคคลสูงกว่ามาก** จึงควรเพิ่ม Bandpass Filter (4–45 Hz), Notch Filter (50/60 Hz), ICA ลบ EOG และ Baseline Subtraction
- K-Means ต้องกำหนดค่า $k$ ล่วงหน้า ส่วน DBSCAN จับกลุ่มได้ไม่ดีในพื้นที่ 37 มิติหากไม่ลดมิติก่อน

### การประยุกต์ใช้งานจริง (Real-World Applications)
- **Brain-Computer Interface (BCI) & Affective Computing:** ระบบตรวจจับความเครียด ความเหนื่อยล้า หรือปรับสื่อ/เกมตามอารมณ์แบบเรียลไทม์
- **Healthcare & Neuromarketing:** ประเมินการตอบสนอง `valence`/`arousal` ต่อดนตรี สื่อโฆษณา หรือการบำบัด
- **Multichannel Time-Series Pipelines:** ต่อยอด `eeg_data_loader.py` และ 10 โมดูลไปยัง ECG, EMG, GSR และเซนเซอร์ IoT ได้โดยตรง

---

## GitHub Setup & Usage

### 1. การติดตั้งและรันทั้ง 10 โมดูล (Step 6)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### 2. ตัวอย่างการโหลดไฟล์ Kaggle DEAP จริงในเครื่อง
```python
import pandas as pd
from eeg_data_loader import (
    ensure_dataset,
    inspect_dataset_schema,
    load_channel_time_file,
    load_features_raw_csv,
    load_kaggle_eeg_directory,
    merge_labels_file,
)

# กรณี 1: ไฟล์ channel x time + ไฟล์ label แยกกัน
row = load_channel_time_file("data_raw/S01G1AllChannels.csv", sampling_rate_hz=128.0)
df_joined = merge_labels_file(pd.DataFrame([row]), "data_raw/labels.csv")

# กรณี 2: ไฟล์ features_raw.csv (time steps x 32 EEG channels)
df_epochs = load_features_raw_csv("features_raw.csv", window_size=128, step=128)
print(inspect_dataset_schema(df_epochs))

# กรณี 3: โหลดทั้งโฟลเดอร์ที่แตกไฟล์ Kaggle หรือใช้ fallback อัตโนมัติ
path_used = ensure_dataset(".")
```

### 3. คำสั่ง Git สำหรับอัปโหลดขึ้น GitHub (`Machine-Learning`)
```powershell
git init
git add .
git commit -m "Update ML-02-Data-Preprocessing: Kaggle DEAP layout, EN headings, TH explanations"
git branch -M main
git remote add origin https://github.com/nattapum21/Machine-Learning.git
git push -u origin main
```

---

## Summary
โปรเจกต์ `ML-02-Data-Preprocessing` จัดโครงสร้างเอกสารด้วย **หัวข้อภาษาอังกฤษและคำอธิบายภาษาไทยครบถ้วน**, รองรับทั้งไฟล์ Kaggle DEAP จริง (`features_raw.csv`, ไฟล์ channel×time และไฟล์ label แยก) และข้อมูลสังเคราะห์อัตโนมัติ พร้อมป้องกันไฟล์ raw ขนาดใหญ่ด้วย `.gitignore` และผ่านการรันทดสอบครบ **`10/10` โมดูล** ในโฟลเดอร์ `outputs/`
