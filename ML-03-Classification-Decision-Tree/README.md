# ML-03-Classification-Decision-Tree

โปรเจกต์ **Step 1: EEG Classification with Decision Tree** สำหรับการเรียนรู้แบบมีผู้สอน (Supervised Classification) โดยใช้ **Decision Tree Classifier** จำแนกอารมณ์และความตื่นตัวจากสัญญาณคลื่นไฟฟ้าสมอง (**EEG**) พร้อมกระบวนการเตรียมข้อมูลแบบป้องกัน **Data Leakage**, การปรับจูนความลึกและการตัดแต่งกิ่ง (Pruning), การประเมินผลครบถ้วน (`Accuracy`, `Precision`, `Recall`, `F1-score`, `RMSE`, `ROC-AUC`) และรองรับการรันทันทีด้วยข้อมูลตัวอย่างสังเคราะห์เมื่อไม่มีไฟล์ดิบในเครื่อง

---

## Project Structure

```text
ML-03-Classification-Decision-Tree/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                                      # สคริปต์หลักเรียก 01-eeg-classification/main.py
└── 01-eeg-classification/
    ├── load_data.py                             # โหลดไฟล์ EEG CSV ในเครื่อง + สร้างข้อมูลตัวอย่าง fallback อัตโนมัติ
    ├── main.py                                  # Preprocessing, Leak-free Split, Decision Tree & Evaluation
    ├── plot_result.py                           # สร้าง Flowchart, Confusion Matrix, Decision Tree และกราฟวิเคราะห์
    └── outputs/
        ├── eeg_classification_flowchart.png     # แผนผังขั้นตอนการทำงาน
        ├── confusion_matrix.png                 # ตาราง Confusion Matrix (Multi-Class & Binary)
        ├── decision_tree.png                    # โครงสร้างต้นไม้ตัดสินใจที่ปรับจูนแล้ว
        ├── depth_curve.png                      # กราฟ Bias-Variance & RMSE ตาม max_depth
        ├── feature_importance.png               # ความสำคัญของฟีเจอร์ EEG (Split vs MI)
        ├── evaluation_metrics.csv               # ตาราง Accuracy, Precision, Recall, F1-score, RMSE, ROC-AUC
        ├── classification_report.csv            # รายงานผลรายคลาส (HVHA, HVLA, LVHA, LVLA)
        ├── dataset_summary.csv                  # สรุปข้อมูลชุดทดลอง
        ├── feature_importance.csv               # คะแนนความสำคัญและ Mutual Information
        ├── max_depth_curve.csv                  # ค่าทดลองตามระดับ max_depth
        ├── ccp_pruning_path.csv                 # เส้นทาง Cost-Complexity Pruning (ccp_alpha)
        └── decision_tree_rules.txt              # กฎการตัดสินใจแบบ If-Else ที่อ่านเข้าใจง่าย
```

---

## Importance of Classification on Labeled Behavioral Data

**Classification (การจำแนกประเภท)** คือการเรียนรู้ความสัมพันธ์จากข้อมูลที่มีป้ายกำกับ (**Labeled Data**) เพื่อทำนายหมวดหมู่ของข้อมูลใหม่ในอนาคต มีความสำคัญมากกับข้อมูลพฤติกรรมและสัญญาณเซนเซอร์ที่เปลี่ยนแปลงตามเวลา ดังนี้:

| โดเมนข้อมูล | ตัวอย่างป้ายกำกับ (Labels) | ประโยชน์หลักของการจำแนกประเภท |
| --- | --- | --- |
| **EEG (คลื่นสมอง)** | อารมณ์ (`HVHA`, `HVLA`, `LVHA`, `LVLA`), เครียด/ผ่อนคลาย, สมาธิ | ใช้สร้าง BCI, ตรวจจับความเครียดหรือความง่วง และประเมินสภาวะจิตใจแบบเรียลไทม์ |
| **ECG (คลื่นไฟฟ้าหัวใจ)** | จังหวะปกติ (`Normal`), หัวใจเต้นผิดจังหวะ (`Arrhythmia`) | ช่วยคัดกรองความเสี่ยงโรคหัวใจและแจ้งเตือนทางการแพทย์ตั้งแต่ระยะเริ่มต้น |
| **Machinery (เครื่องจักร)** | ปกติ (`Healthy`), สึกหรอ (`Bearing Fault`), ผิดปกติ (`Overheat`) | สนับสนุนการบำรุงรักษาเชิงพยากรณ์ (**Predictive Maintenance**) ลดเวลาเครื่องหยุดทำงาน |
| **Power (ระบบไฟฟ้า)** | โหลดปกติ, ไฟกระชาก, ความผิดปกติของสายส่ง (`Fault / Anomaly`) | ช่วยวางแผนโหลดพลังงาน ป้องกันไฟดับ และเพิ่มเสถียรภาพของโครงข่ายไฟฟ้า |

---

## Binary vs. Multi-Class Classification

| หัวข้อ | Binary Classification (2 คลาส) | Multi-Class Classification (มากกว่า 2 คลาส) |
| --- | --- | --- |
| **จำนวนคลาส** | 2 ค่า เช่น `0 / 1`, `Yes / No`, `Low / High` | 3 คลาสขึ้นไป เช่น `HVHA`, `HVLA`, `LVHA`, `LVLA` |
| **ตัวอย่างในโดเมน EEG** | จำแนกความตื่นตัว **สูง vs ต่ำ** (`High` vs `Low Arousal`) หรือเครียด vs ปกติ | จำแนกอารมณ์ตาม **Russell's Circumplex 4 Quadrants** |
| **ตัวอย่างในโดเมนอื่น** | ตรวจพบความเสียหายของเครื่องจักร (`Fault` vs `Normal`) | จำแนกชนิดความผิดปกติหลายประเภทของเครื่องจักรหรือคลื่น ECG |
| **ความซับซ้อน** | ขอบเขตการตัดสินใจง่ายกว่า ตีความได้ตรงไปตรงมา | ต้องแยกหลายคลาสพร้อมกัน มีโอกาสสับสนระหว่างคลาสที่ใกล้เคียงกันมากขึ้น |
| **ตัวชี้วัดที่ใช้** | Accuracy, Precision, Recall, F1, ROC-AUC, RMSE | Macro/Weighted Precision, Recall, F1, One-vs-Rest ROC-AUC, Confusion Matrix, RMSE |

> ในโปรเจกต์นี้ทดลอง **ทั้งสองรูปแบบ** โดยเปรียบเทียบ Multi-Class (4 อารมณ์: `HVHA`, `HVLA`, `LVHA`, `LVLA`) กับ Binary (ความตื่นตัว `High` vs `Low`) บนชุดข้อมูล EEG เดียวกัน

---

## Referenced EEG Datasets (Lab 3)

1. **Kaggle — EEG Dataset (`samnikolas/eeg-dataset`):** [https://www.kaggle.com/datasets/samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) (โครงสร้างพื้นฐานจาก DEAP 32 ช่องสัญญาณ EEG)
2. **Kaggle — EEG Dataset (`quands/eeg-dataset`):** [https://www.kaggle.com/datasets/quands/eeg-dataset](https://www.kaggle.com/datasets/quands/eeg-dataset)
3. **Kaggle — EEG Emotion and Stress Recognition Dataset (`freshersstaff/eeg-emotion-and-stress-recognition-dataset`):** [https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)

> ไฟล์ `01-eeg-classification/load_data.py` จะค้นหาไฟล์ CSV ในเครื่องก่อน (เช่น `01-eeg-classification/data_raw/*.csv`, `eeg_emotion_deap.csv`, `features_raw.csv`) และหากยังไม่มีไฟล์ดิบ จะสร้างชุดข้อมูลตัวอย่างสังเคราะห์แบบ DEAP 32 ช่องสัญญาณ (**656 แถว** พร้อมแถวซ้ำ 16 แถว, ค่าว่าง 208 ช่อง และสัญญาณรบกวน EOG/EMG) ให้อัตโนมัติเพื่อให้โค้ดรันได้ทันทีโดยไม่เกิดข้อผิดพลาด

---

## EEG Decision Tree Workflow

![EEG Classification Flowchart](./01-eeg-classification/outputs/eeg_classification_flowchart.png)

### 1. Input Data
- สัญญาณ EEG มาตรฐาน 10–20 จำนวน **32 ช่อง** (`Fp1`–`Pz`) ร่วมกับพลังงานคลื่นความถี่ 5 ย่าน (**`delta`, `theta`, `alpha`, `beta`, `gamma`**) รวม **37 ฟีเจอร์พื้นฐาน** จากผู้ทดลอง **32 คน (`S01`–`S32`)**
- ป้ายกำกับเป้าหมายคือ `emotion_label` 4 คลาส ได้แก่ **`HVHA`** (สุข/ตื่นเต้น), **`HVLA`** (สงบ/ผ่อนคลาย), **`LVHA`** (เครียด/โกรธ), **`LVLA`** (เศร้า/อ่อนล้า)
- **การป้องกัน Label Leakage:** ตัดคอลัมน์คะแนนอารมณ์ (`valence`, `arousal`, `dominance`, `liking`) และ metadata ออกจากชุดฟีเจอร์ทั้งหมด

### 2. Preprocessing (Leak-Free)
- **Deduplication:** ลบแถวซ้ำออกก่อนแบ่งข้อมูล (`656 → 640 แถว`)
- **Train/Test Split ก่อน Fit ตัวแปลงข้อมูล:**
  - **Primary Split:** `GroupShuffleSplit` แบบ **Subject-Wise (75/25)** (`Train = 480`, `Test = 160`) เพื่อไม่ให้ข้อมูลผู้ทดลองคนเดียวกันรั่วข้าม Train และ Test
  - **Comparison Split:** `Stratified Split (80/20)` เพื่อเทียบผลลัพธ์กับการแบ่งแบบสุ่มตามสัดส่วนคลาส
- **Missing Value Handling:** เติมค่าว่าง 208 ช่องด้วย `SimpleImputer(strategy="median")` โดยคำนวณค่ามัธยฐานจาก **Train set เท่านั้น**
- **Outlier Clipping:** ตัดค่าสุดโต่งของสัญญาณรบกวน EOG/EMG ด้วย `IQRClipper (1.5 × IQR)` ที่ fit บน Train set
- **Feature Extraction & Selection:** สกัดฟีเจอร์ทางประสาทวิทยา 18 ตัว (รวมเป็น **55 ฟีเจอร์**) เช่น `faa_f4_f3`, `faa_af4_af3`, `hemispheric_asym`, ค่าเฉลี่ยรายบริเวณสมอง (`frontal/central/temporal/parietal/occipital_mean`), Differential Entropy proxy, `alpha_beta_ratio`, `theta_beta_ratio`, `gamma_alpha_ratio`, `engagement_index`, `total_band_power`, `eeg_spatial_rms` และทดสอบการคัดฟีเจอร์ด้วย `mutual_info_classif` (Top-15)
- **Scaling:** ปรับสเกลด้วย `StandardScaler` (fit บน Train set เท่านั้น) พร้อมเปรียบเทียบกับข้อมูลที่ **ไม่ปรับสเกล** เพื่อแสดงให้เห็นว่า Decision Tree **ไม่ไวต่อสเกล (Scale-Invariant)**

### 3. Learning (Decision Tree Classifier)
- ทดลองเปรียบเทียบ **Unpruned Baseline** (ไม่จำกัดความลึก) กับ **Tuned Decision Tree** ผ่าน 5-Fold Cross-Validation (`GroupKFold` สำหรับ Subject-Wise):
  - **เกณฑ์การแบ่ง (Criterion):** `gini` vs `entropy`
  - **Pre-Pruning:** `max_depth` (`3–6`) และ `min_samples_leaf` (`1, 2, 4`)
  - **Post-Pruning:** Minimal Cost-Complexity Pruning (`ccp_alpha = 0.005952`)
- โมเดลที่เลือกได้คือ `criterion='gini'`, `max_depth=5`, `min_samples_leaf=4`, `ccp_alpha=0.005952` (โครงสร้างจริงที่ถูกตัดแต่งแล้ว: **`depth = 4`, `leaves = 8`**)

![Decision Tree Structure](./01-eeg-classification/outputs/decision_tree.png)

> โหนดรากของต้นไม้แบ่งด้วย **`engagement_index <= 0.411`** (แยกกลุ่มตื่นตัวต่ำ vs สูง) จากนั้นฝั่งซ้ายใช้ **`occipital_mean <= 4.183`** (แยกสงบ `HVLA` vs เศร้า `LVLA`) ส่วนฝั่งขวาใช้ **`faa_af4_af3 <= 2.593`** (Frontal Alpha Asymmetry แยกเครียด `LVHA` vs ตื่นเต้น `HVHA`) ซึ่งสอดคล้องกับทฤษฎีอารมณ์ทาง EEG — ดูข้อความกฎทั้งหมดได้ที่ [`decision_tree_rules.txt`](./01-eeg-classification/outputs/decision_tree_rules.txt)

### 4. Evaluation & Experimental Results

ผลการทดลองจากไฟล์ [`evaluation_metrics.csv`](./01-eeg-classification/outputs/evaluation_metrics.csv) (ตัวชี้วัดหลัก: `Accuracy`, `Precision`, `Recall`, `F1-score`, `RMSE` และ `ROC-AUC`):

| Model | Task | Split | Depth / Leaves | Accuracy | Precision | Recall | F1-score | RMSE (Label) | RMSE (Prob) | ROC-AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **DT Baseline (Unpruned, Base 37)** | Multi-Class | Subject-Wise (75/25) | 8 / 30 | 0.8938 | 0.8921 | 0.8919 | 0.8912 | 0.5590 | 0.2305 | 0.9283 |
| **DT Tuned Best (Scaled + Engineered 55)** | Multi-Class | Subject-Wise (75/25) | 4 / 8 | **0.9625** | **0.9650** | **0.9643** | **0.9630** | **0.3062** | **0.1327** | **0.9789** |
| **DT Tuned Best (Unscaled + Engineered 55)** | Multi-Class | Subject-Wise (75/25) | 4 / 8 | 0.9625 | 0.9650 | 0.9643 | 0.9630 | 0.3062 | 0.1327 | 0.9789 |
| **DT Tuned Best (Top-15 MI Selected)** | Multi-Class | Subject-Wise (75/25) | 5 / 9 | 0.9500 | 0.9533 | 0.9516 | 0.9505 | 0.3536 | 0.1420 | 0.9881 |
| **DT Tuned Best (Scaled + Engineered 55)** | Multi-Class | Stratified (80/20) | 4 / 7 | 0.9688 | 0.9690 | 0.9682 | 0.9682 | 0.2795 | 0.1254 | 0.9773 |
| **DT Binary Arousal (High vs Low)** | Binary | Subject-Wise (75/25) | 3 / 6 | **0.9812** | **0.9814** | **0.9812** | **0.9812** | **0.1369** | **0.1369** | **0.9812** |

![Confusion Matrix Comparison](./01-eeg-classification/outputs/confusion_matrix.png)

![Bias-Variance Depth Curve](./01-eeg-classification/outputs/depth_curve.png)

![EEG Feature Importance](./01-eeg-classification/outputs/feature_importance.png)

### 5. Expected Outcomes
1. **การสกัดฟีเจอร์และ Pruning ยกระดับผลชัดเจน:** `F1-score` เพิ่มจาก `0.8912 → 0.9630` และ `RMSE` ลดลงจาก `0.5590 → 0.3062` ขณะที่ขนาดต้นไม้ลดจาก **30 leaves เหลือเพียง 8 leaves**
2. **Scale Invariance ยืนยันได้จริง:** Decision Tree บนข้อมูล Scaled และ Unscaled ได้ผลลัพธ์ **เท่ากันทุกตัวเลข** (`F1 = 0.9630`, `RMSE = 0.3062`)
3. **Binary ง่ายกว่า Multi-Class:** การจำแนกแบบ Binary (`High` vs `Low Arousal`) ทำได้ `Accuracy = 0.9812` และ `RMSE = 0.1369` ด้วยต้นไม้ตื้นเพียง `depth = 3`
4. **ตีความได้ด้วยกฎทางประสาทวิทยา:** ฟีเจอร์สำคัญ 5 อันดับแรกของต้นไม้ (`occipital_mean`, `engagement_index`, `faa_af4_af3`, `faa_f4_f3`, `central_mean`) ล้วนเป็นฟีเจอร์ EEG ที่สกัดขึ้นจากความรู้โดเมน

### 6. Limitations
- **ข้อมูล fallback เป็นข้อมูลสังเคราะห์:** ชุดข้อมูลจริงจาก Kaggle มีสัญญาณรบกวน (EOG/EMG), non-stationarity และความแตกต่างระหว่างบุคคลสูงกว่านี้ จึงควรเพิ่ม Bandpass/Notch Filter และ ICA เมื่อใช้กับข้อมูลดิบจริง
- **ความอ่อนไหวของต้นไม้เดี่ยว (High Variance):** การเปลี่ยนชุดข้อมูลฝึกเพียงเล็กน้อยอาจทำให้โครงสร้างการแบ่งโหนดเปลี่ยนได้ จึงมักต่อยอดไปยัง Ensemble เช่น Random Forest หรือ Gradient Boosting
- **ขอบเขตการตัดสินใจแบบตั้งฉากแกน (Axis-Aligned Splits):** อาจไม่เหมาะกับความสัมพันธ์เชิงเส้นทแยงมุมระหว่างหลายช่องสัญญาณ EEG

### 7. Applications
- **Brain-Computer Interface (BCI) & Affective Computing:** ระบบตรวจจับความเครียด ความง่วง หรือปรับเนื้อหาสื่อ/เกมตามอารมณ์ผู้ใช้
- **Healthcare Screening:** ระบบช่วยประเมินความเครียด ภาวะวิตกกังวล หรือความเหนื่อยล้าทางสมองที่อธิบายเหตุผลได้ (Explainable AI)
- **Industrial & Energy Monitoring:** นำไปประยุกต์ใช้กับข้อมูลเซนเซอร์ ECG, เครื่องจักร และระบบไฟฟ้าที่มีป้ายกำกับได้ทันที

---

## Usage

### Run Locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

หากต้องการใช้ชุดข้อมูล Kaggle EEG จริง ให้วางไฟล์ CSV ที่มีป้ายกำกับไว้ใน `01-eeg-classification/data_raw/` แล้วรัน `python main.py` ได้ทันที (โฟลเดอร์ `data_raw/` และไฟล์ `*_raw.csv` ถูกข้ามไว้ใน `.gitignore` เพื่อป้องกันการอัปโหลดไฟล์ขนาดใหญ่ขึ้น GitHub)

### Outputs
- ตารางผลลัพธ์: [`evaluation_metrics.csv`](./01-eeg-classification/outputs/evaluation_metrics.csv), [`classification_report.csv`](./01-eeg-classification/outputs/classification_report.csv), [`feature_importance.csv`](./01-eeg-classification/outputs/feature_importance.csv)
- กฎต้นไม้ตัดสินใจ: [`decision_tree_rules.txt`](./01-eeg-classification/outputs/decision_tree_rules.txt)
- ภาพประกอบ: [`eeg_classification_flowchart.png`](./01-eeg-classification/outputs/eeg_classification_flowchart.png), [`confusion_matrix.png`](./01-eeg-classification/outputs/confusion_matrix.png), [`decision_tree.png`](./01-eeg-classification/outputs/decision_tree.png), [`depth_curve.png`](./01-eeg-classification/outputs/depth_curve.png), [`feature_importance.png`](./01-eeg-classification/outputs/feature_importance.png)
