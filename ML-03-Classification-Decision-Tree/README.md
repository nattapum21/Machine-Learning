# ML-03-Classification-Decision-Tree

โปรเจกต์ **Step 1: EEG Emotion & Arousal Classification with Decision Tree** สำหรับการเรียนรู้แบบมีผู้สอน (**Supervised Classification**) โดยใช้ **`DecisionTreeClassifier`** จำแนกอารมณ์และความตื่นตัวจากสัญญาณคลื่นไฟฟ้าสมอง (**EEG**) อ้างอิงชุดข้อมูลจาก **Lab 3 (Kaggle)** ทั้ง 3 ชุด พร้อมการเตรียมข้อมูลแบบป้องกัน **Data Leakage**, การวิเคราะห์การแบ่งโหนดและตัดแต่งกิ่ง (**Pre-Pruning & Minimal Cost-Complexity Pruning**), การประเมินผลครบทั้ง **Multi-Class (4 อารมณ์)** และ **Binary (High vs Low Arousal)** และเอกสารฉบับสมบูรณ์ด้วย **หัวข้อภาษาอังกฤษและคำอธิบายภาษาไทยเชิงลึก**

---

## Project Overview & Referenced Datasets

### Referenced Kaggle EEG Datasets (Lab 3)
1. **DEAP-based EEG Dataset (`samnikolas/eeg-dataset`):** [https://www.kaggle.com/datasets/samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset) — สัญญาณคลื่นสมอง 32 ช่องตามมาตรฐานสากล 10–20 พร้อมคะแนนอารมณ์ตามกรอบ Valence/Arousal
2. **EEG Dataset (`quands/eeg-dataset`):** [https://www.kaggle.com/datasets/quands/eeg-dataset](https://www.kaggle.com/datasets/quands/eeg-dataset) — ข้อมูลสัญญาณ EEG สำหรับทดลองสกัดฟีเจอร์และการจำแนกประเภท
3. **EEG Emotion and Stress Recognition Dataset (`freshersstaff/eeg-emotion-and-stress-recognition-dataset`):** [https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) — ข้อมูล EEG สำหรับการจำแนกอารมณ์และระดับความเครียด

### Repository & Module Structure
```text
ML-03-Classification-Decision-Tree/
├── README.md                                  # เอกสารหลัก (English headings + detailed Thai explanations)
├── requirements.txt                           # pandas, numpy, scikit-learn, matplotlib, seaborn
├── .gitignore                                 # ข้ามแคช, .venv และไฟล์ raw dataset ขนาดใหญ่
├── main.py                                    # สคริปต์หลักเรียก 01-eeg-classification/main.py
└── 01-eeg-classification/
    ├── load_data.py                           # โหลด CSV (tabular & channel×time) + fallback สังเคราะห์
    ├── main.py                                # Pipeline เตรียมข้อมูล, CV, Pruning, Metrics & Export
    ├── plot_result.py                         # สร้าง Flowchart, Confusion Matrix, Tree, Depth & MI PNGs
    └── outputs/
        ├── workflow_flowchart.png             # แผนผังขั้นตอนการทำงานแบบเส้นตรง
        ├── confusion_matrix.png               # Confusion Matrix (Baseline / depth=4, leaves=12 / Binary)
        ├── decision_tree.png                  # แผนภาพ Decision Tree (depth=4, leaves=12, nodes=23)
        ├── depth_curve.png                    # กราฟ Bias-Variance Tradeoff และ Test RMSE ตาม max_depth
        ├── feature_importance.png             # เปรียบเทียบ Split Importance กับ Mutual Information
        ├── metrics.csv                        # ตารางรวมผลลัพธ์ทุกโมเดล
        ├── classification_report.csv          # รายงานผลรายคลาส (HVHA, HVLA, LVHA, LVLA)
        ├── feature_importance.csv             # คะแนนความสำคัญและ Mutual Information ทั้ง 19 ฟีเจอร์
        ├── max_depth_curve.csv                # ค่าทดลองตาม max_depth = 1..None
        ├── ccp_pruning_path.csv               # เส้นทาง Cost-Complexity Pruning (ccp_alpha)
        └── decision_tree_rules.txt            # กฎการตัดสินใจแบบ If-Else ในหน่วยจริง
```

![EEG Classification Workflow](./01-eeg-classification/outputs/workflow_flowchart.png)

---

## Importance of Classification on Labeled Behavioral & Physiological Data

**Classification (การจำแนกประเภท)** คือกระบวนการเรียนรู้ฟังก์ชัน $f: X \to y$ จากชุดข้อมูลที่มีป้ายกำกับ (**Labeled Data**) เพื่อจัดหมวดหมู่ข้อมูลใหม่โดยอัตโนมัติ มีความสำคัญอย่างยิ่งต่อข้อมูลพฤติกรรมและสัญญาณสรีรวิทยา/เซนเซอร์ที่มีลักษณะเปลี่ยนแปลงตามเวลา (Time-Series / Multichannel Signals):

| โดเมนข้อมูล | ลักษณะสัญญาณนำเข้า (Features) | ตัวอย่างป้ายกำกับ (Labels) | ความสำคัญและการใช้งานจริง |
| --- | --- | --- | --- |
| **EEG (Electroencephalography)** | แรงดันไฟฟ้ารายขั้ว (µV) และพลังงานคลื่นความถี่ `delta`, `theta`, `alpha`, `beta`, `gamma` | อารมณ์ (`HVHA`, `HVLA`, `LVHA`, `LVLA`), เครียด/ผ่อนคลาย, สมาธิ/ง่วง | เข้าใจสภาวะจิตใจและสมองแบบเรียลไทม์ รองรับระบบ BCI, Neurofeedback และ Affective Computing |
| **ECG (Electrocardiogram)** | จังหวะหัวใจ (RR interval), รูปคลื่น P–QRS–T, อัตราการเต้นหัวใจ | จังหวะปกติ (`Normal`), เต้นผิดจังหวะ (`Arrhythmia`), ภาวะเสี่ยงหัวใจล้มเหลว | คัดกรองความผิดปกติของหัวใจได้ต่อเนื่อง ลดภาระแพทย์และช่วยแจ้งเตือนล่วงหน้า |
| **Machinery / Industrial Sensors** | แรงสั่นสะเทือน (Vibration), กระแสไฟมอเตอร์, อุณหภูมิ, เสียง | ปกติ (`Healthy`), ตลับลูกปืนสึกหรอ (`Bearing Fault`), ร้อนเกิน (`Overheat`) | สนับสนุนการบำรุงรักษาเชิงพยากรณ์ (**Predictive Maintenance**) ลดเวลาหยุดสายการผลิต (Downtime) |
| **Electric Power Consumption** | กำลังไฟฟ้า (kW), แรงดัน, กระแส, ความถี่ และโปรไฟล์โหลดตามช่วงเวลา | โหลดปกติ, ช่วงพีค (`Peak Load`), ไฟกระชาก/สายส่งขัดข้อง (`Fault / Anomaly`) | วางแผนจ่ายพลังงาน สมดุลโหลดโครงข่ายไฟฟ้า และป้องกันปัญหาไฟดับในระบบ Smart Grid |

### End-to-End Training & Evaluation Workflow
1. **Data Collection & Labeling:** เก็บสัญญาณดิบจากเซนเซอร์พร้อมป้ายกำกับที่เชื่อถือได้ (เช่น คะแนนประเมินตนเอง SAM บนสเกล 1–9 ในงาน EEG หรือบันทึกอาการเสียของเครื่องจักร)
2. **Preprocessing & Feature Extraction:** กรองสัญญาณรบกวน จัดการค่าว่าง ตัดค่าสุดโต่ง สกัดฟีเจอร์สำคัญ และแบ่ง Train/Test แบบไม่รั่วไหล (**Leak-Free Split**)
3. **Model Training:** ให้โมเดล (เช่น `DecisionTreeClassifier`) เรียนรู้รูปแบบที่แยกแต่ละคลาสบน **Train set** โดยไม่เห็นข้อมูลทดสอบ
4. **Validation & Evaluation:** ปรับพารามิเตอร์ด้วย Cross-Validation และวัดประสิทธิภาพบน **Test set** ที่ไม่เคยเห็นมาก่อน เพื่อให้มั่นใจว่าโมเดลใช้งานจริงกับข้อมูลใหม่ได้ (Generalization)

---

## Binary vs. Multi-Class Classification

| มิติ | Binary Classification (2 คลาส) | Multi-Class Classification (มากกว่า 2 คลาส) |
| --- | --- | --- |
| **จำนวนคลาสเป้าหมาย** | 2 คลาส เช่น `0 / 1`, `Normal / Fault`, `Low / High` | 3 คลาสขึ้นไป เช่น **4 คลาสอารมณ์ EEG (`HVHA`, `HVLA`, `LVHA`, `LVLA`)** |
| **ตัวอย่างในโดเมน EEG** | จำแนกความตื่นตัว **สูง vs ต่ำ** (`High` = `HVHA/LVHA` vs `Low` = `HVLA/LVLA`) หรือ เครียด vs ไม่เครียด | จำแนกอารมณ์ตาม **Russell's Circumplex Model**: `HVHA` (สุข/ตื่นเต้น), `HVLA` (สงบ/ผ่อนคลาย), `LVHA` (เครียด/โกรธ), `LVLA` (เศร้า/อ่อนล้า) |
| **ความซับซ้อนของขอบเขต** | แยกเพียงหนึ่งแกนหรือหนึ่งเงื่อนไขหลัก ใช้ต้นไม้ตื้นกว่า | ต้องแยกหลายมิติพร้อมกัน (Valence และ Arousal) โอกาสสับสนระหว่างคลาสใกล้เคียงสูงขึ้น |
| **แนวทางวัดผล** | Confusion Matrix `2×2`, Accuracy, Precision, Recall, F1, ROC-AUC, RMSE | Confusion Matrix `K×K`, Macro/Weighted Precision/Recall/F1, One-vs-Rest ROC-AUC, RMSE |

### Interpretation of Evaluation Metrics
- **`Accuracy`:** สัดส่วนการทำนายถูกต้องทั้งหมดต่อจำนวนตัวอย่างทั้งหมด ($\frac{TP + TN}{\text{Total}}$) — อ่านง่ายและแม่นยำดีเมื่อคลาสสมดุล (Balanced Classes)
- **`Precision` (Macro):** ในทุกตัวอย่างที่โมเดลทายว่าเป็นคลาสนั้น มีกี่ส่วนที่ถูกจริง ($\frac{TP}{TP + FP}$) — สำคัญเมื่อต้องการลด **False Positive** (เช่น ไม่อยากเตือนไฟไหม้/ความเครียดผิดพลาด)
- **`Recall` (Macro):** จากตัวอย่างของคลาสนั้นทั้งหมดที่มีจริง โมเดลตรวจจับได้กี่ส่วน ($\frac{TP}{TP + FN}$) — สำคัญเมื่อต้องการลด **False Negative** (เช่น ไม่อยากพลาดอาการหัวใจเต้นผิดจังหวะหรือเครื่องจักรเสีย)
- **`F1-score` (Macro):** ค่าเฉลี่ยฮาร์มอนิกระหว่าง Precision และ Recall ($\frac{2PR}{P+R}$) — เป็นตัวชี้วัดสมดุลหลักเมื่อประเมินคุณภาพโมเดล Multi-Class
- **`RMSE` (Root Mean Squared Error):** ในงานนี้รายงานทั้ง:
  - **`RMSE (Label)`:** $\sqrt{\frac{1}{n}\sum (y_i - \hat{y}_i)^2}$ วัดความคลาดเคลื่อนเชิงตัวเลขระหว่างรหัสคลาสจริง (`0..3`) กับรหัสคลาสที่ทาย (ยิ่งต่ำยิ่งดี แต่ขึ้นกับลำดับตัวเลขของป้ายกำกับด้วย จึงควรอ่านคู่กับ Accuracy/F1 เสมอ)
  - **`RMSE (Prob)`:** $\sqrt{\text{Brier Score}}$ วัดความคลาดเคลื่อนของความน่าจะเป็นที่โมเดลทำนายเทียบกับป้ายกำกับจริงแบบ One-Hot (ยิ่งต่ำยิ่งเชื่อถือความน่าจะเป็นได้ดี)

---

## Step 1: Data Grouping Principles, Similarity & Factors Affecting Outcomes

- **Clustering / Grouping Concepts vs. Supervised Classification:** การจัดกลุ่ม (**Clustering** เช่น K-Means) จัดกลุ่มข้อมูลจากความใกล้เคียงกันของฟีเจอร์โดยไม่มีป้ายกำกับ ส่วน **Classification** (Decision Tree) ใช้ป้ายกำกับจริงกำกับการแบ่งกลุ่มย่อยเพื่อลดความไม่บริสุทธิ์ของคลาส (**Class Impurity**) ในแต่ละโหนด
- **Similarity / Distance vs. Recursive Partitioning:** อัลกอริทึมเชิงระยะทาง (Euclidean, Manhattan, Cosine) วัดความคล้ายคลึงจากระยะห่างระหว่างเวกเตอร์ จึงไวต่อหน่วยวัดและ outliers ส่วน **Decision Tree** ใช้เงื่อนไขตั้งฉากแกน (**Axis-Aligned Splits**: $x_j \le t$) เพื่อสร้างกล่องภูมิภาคการตัดสินใจ (Decision Regions) ทำให้ **ไม่ไวต่อสเกล (Scale-Invariant)** และอ่านกฎได้โดยตรง
- **Factors Affecting Classification Outcomes:**
  1. **Channel Noise & Artifacts:** สัญญาณกระพริบตา (**EOG** บน `Fp1, Fp2`), คลื่นกล้ามเนื้อขากรรไกร (**EMG** บน `T7, T8`) และค่าความต้านทานขั้วไฟฟ้าสูง ทำให้ค่าเฉลี่ย/พลังงานคลื่นผิดเพี้ยนจนเกิดจุดตัดหลอก (Spurious Splits)
  2. **Subject Variability:** ผู้ทดลองแต่ละคนมีค่าฐานแรงดันไฟฟ้าและความเด่นของคลื่น Alpha/Beta ต่างกัน การประเมินข้ามผู้ทดลองคนใหม่ (**Subject-Wise Split**) จึงยากกว่าการแบ่งสุ่มภายในกลุ่มเดิม
  3. **Class Balance:** หากจำนวนตัวอย่างแต่ละคลาสไม่เท่ากัน ค่า Accuracy และ Gini Impurity จะเอียงไปทางคลาสใหญ่ (Majority Class) ควรตรวจสอบทั้ง `Macro F1` และ `Confusion Matrix`
  4. **Tree Depth & Splitting Criteria:** หาก `max_depth` สูงเกินไป ต้นไม้จะแตกใบย่อยเพื่อจำ noise ในข้อมูลฝึก (**Overfitting** — Train สูงแต่ Test/CV ตก) หากตื้นเกินไปจะเกิด **Underfitting**

---

## Step 2: Data Preparation

### 2.1 Flexible Data Loading (`01-eeg-classification/load_data.py`)
- **Tabular Labeled CSV:** ตรวจหา `01-eeg-classification/data_raw/eeg_labeled.csv`, `features_raw.csv` หรือ `eeg_emotion_deap.csv` โดยตัดคอลัมน์ `Unnamed:*` และคะแนนประเมินตนเอง (`valence, arousal, dominance, liking`) ออกจากฟีเจอร์เพื่อป้องกัน **Label Leakage**
- **Channel-as-Rows / Time-as-Columns CSV:** รองรับรูปแบบไฟล์ DEAP ที่แถวแทนขั้วไฟฟ้าและคอลัมน์แทนจุดเวลา ด้วย `load_channel_time_csv()` พร้อมคำนวณค่าเฉลี่ยต่อช่องสัญญาณและสกัดพลังงานคลื่นความถี่ 5 ย่านด้วย **FFT PSD** แล้วรวมกับไฟล์ `*label*.csv`
- **Synthetic Fallback Dataset:** เมื่อไม่พบไฟล์ดิบในเครื่อง ระบบจะสร้างข้อมูลสังเคราะห์แบบ DEAP จำนวน **400 แถว × 19 ฟีเจอร์** (14 ขั้วไฟฟ้า: `Fp1, AF3, F3, F4, AF4, Fp2, C3, Cz, C4, T7, T8, O1, Oz, O2` + 5 ย่านความถี่: `delta_power, theta_power, alpha_power, beta_power, gamma_power`, 4 คลาสสมดุลคลาสละ 100 แถว) พร้อมฉีดค่าว่าง **24 ช่อง** ใน `Fp1`, `F4`, `alpha_power` เพื่อทดสอบการเติมค่าว่างจริง

### 2.2 Leak-Free Preprocessing Steps (`01-eeg-classification/main.py`)
1. **Deduplication & Target Encoding:** ลบแถวซ้ำ (`400 → 400`) และแปลงป้ายกำกับ `HVHA`, `HVLA`, `LVHA`, `LVLA` เป็นรหัส `0..3` ด้วย `LabelEncoder`
2. **Train/Test Split First:** แบ่งแบบ `Stratified 80/20` (`Train = 320`, `Test = 80`, `random_state=42`) **ก่อน** fit ตัวแปลงข้อมูลทุกชนิด เพื่อป้องกัน **Data Leakage**
3. **Missing Value Handling:** ใช้ `SimpleImputer(strategy="median")` โดยคำนวณค่ามัธยฐานจาก **Train set เท่านั้น** แล้วเติมครบทั้ง 24 ช่องใน Train/Test
4. **Outlier Clipping:** ใช้ `IQRClipper(factor=1.5)` คำนวณขอบล่าง/บน $[Q_1 - 1.5\cdot\text{IQR},\ Q_3 + 1.5\cdot\text{IQR}]$ จาก Train set เพื่อลดอิทธิพลของ EOG/EMG spikes
5. **Feature Selection (`mutual_info_classif`):** คำนวณค่า Mutual Information บน Train set และคัด **Top-10 ฟีเจอร์** ที่มีสารสนเทศเกี่ยวกับอารมณ์สูงสุด:
   - **Spectral Band Powers (5):** `gamma_power`, `beta_power`, `alpha_power`, `theta_power`, `delta_power`
   - **Channel Features (5):** `F4`, `O2`, `O1`, `F3`, `Fp1`
6. **Scaling Considerations (`StandardScaler`):** Fit `StandardScaler` บน Train set เพื่อเปรียบเทียบผล **Scaled vs Unscaled** โดยพิสูจน์ได้ว่า Decision Tree ไม่เปลี่ยนผลลัพธ์เมื่อปรับสเกล แต่ยังคงเก็บชุดข้อมูลค่าจริง (Unscaled) ไว้ใช้แสดงผลต้นไม้ `decision_tree.png` และกฎ If-Else เพื่อให้อ่านเกณฑ์การตัดในหน่วยจริง (µV / Power) ได้ง่าย

---

## Step 3: Learning Algorithm & Python Implementation

### 3.1 Decision Tree (CART) Principles
`DecisionTreeClassifier` ใน `scikit-learn` สร้างต้นไม้จากบนลงล่าง (**Top-Down Greedy Recursive Splitting**) โดยเลือกฟีเจอร์และจุดตัด $(j, t)$ ที่ให้ค่าความไม่บริสุทธิ์ถ่วงน้ำหนักหลังแบ่งต่ำที่สุด:

- **Gini Impurity** (ค่าเริ่มต้นที่ใช้ในโปรเจกต์):
  $$G(m) = 1 - \sum_{k=1}^{K} p_{m,k}^{2}$$
- **Entropy** (ใช้เปรียบเทียบใน CV และ Binary Arousal):
  $$H(m) = -\sum_{k=1}^{K} p_{m,k} \log_2(p_{m,k})$$
- **Pre-Pruning:** จำกัดความลึก `max_depth=4` และ `min_samples_leaf=2` เพื่อหยุดการแตกแขนงก่อนที่ต้นไม้จะจำ noise
- **Post-Pruning (`ccp_alpha`):** ตัดแต่งกิ่งด้วย Minimal Cost-Complexity Pruning $R_\alpha(T) = R(T) + \alpha |T|$ โดยค่าที่คัดจาก 5-Fold CV คือ `ccp_alpha = 0.012027`

### 3.2 Training & Prediction Flow (`01-eeg-classification/main.py`)
```python
# 1. Split first (zero leakage)
idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=42)

# 2. Fit preprocessing on training split only
imputer = SimpleImputer(strategy="median").fit(X_tr_raw)
clipper = IQRClipper(factor=1.5).fit(X_tr_imp)

# 3. Train Decision Tree (depth=4, min_samples_leaf=2 -> leaves=12)
dt_pre = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=2, random_state=42)
dt_pre.fit(X_tr_clean, y_tr)

# 4. Predict & evaluate on held-out test set
y_pred = dt_pre.predict(X_te_clean)
```
การทำนายตัวอย่างใหม่จะเดินจาก **Root Node** ลงไปยัง **Leaf Node** ตามเงื่อนไข `True` (ซ้าย) / `False` (ขวา) ในแต่ละระดับจนได้คลาสที่มีสัดส่วนสูงสุด (และ `predict_proba` สำหรับความน่าจะเป็นรายคลาส)

---

## Step 4: Experimental Results & Evaluation

### 4.1 Exact Metrics Table (`outputs/metrics.csv`)
| Model | Task | Features | Depth / Leaves | Train F1 | CV F1 (Mean ± Std) | Accuracy | Precision | Recall | F1-score | RMSE | RMSE (Prob) | ROC-AUC |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Unpruned** | Multi-Class | 19 | 6 / 16 | 1.0000 | 0.9247 ± 0.0268 | 0.9125 | 0.9190 | 0.9125 | 0.9139 | 0.4873 | 0.2092 | 0.9417 |
| **Pre-Pruned (`depth=4`, All 19)** | **Multi-Class** | **19** | **4 / 12** | **0.9813** | **0.9433 ± 0.0160** | **0.8875** | **0.9025** | **0.8875** | **0.8902** | **0.5123** | **0.2236** | **0.9405** |
| **CCP-Pruned (`α=0.0120`, Top-10)** | Multi-Class | 10 | 3 / 6 | 0.9719 | 0.9590 ± 0.0126 | 0.8875 | 0.8940 | 0.8875 | 0.8882 | 0.5809 | 0.2334 | 0.9305 |
| **Tuned Best (Scaled, Top-10)** | Multi-Class | 10 | 3 / 8 | 0.9781 | 0.9591 ± 0.0126 | 0.8875 | 0.9025 | 0.8875 | 0.8902 | 0.5123 | 0.2135 | 0.9518 |
| **Tuned Best (Unscaled, Top-10)** | Multi-Class | 10 | 3 / 8 | 0.9781 | 0.9591 ± 0.0126 | 0.8875 | 0.9025 | 0.8875 | 0.8902 | 0.5123 | 0.2135 | 0.9518 |
| **Binary Arousal (High vs Low)** | **Binary** | **10** | **3 / 5** | **0.9969** | **0.9781 ± 0.0159** | **0.9750** | **0.9750** | **0.9750** | **0.9750** | **0.1581** | **0.1581** | **0.9750** |

### 4.2 Per-Class Report (`outputs/classification_report.csv`)
| Emotion Quadrant | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| **`HVHA`** (สุข / ตื่นเต้น) | 0.8500 | 0.8500 | 0.8500 | 20 |
| **`HVLA`** (สงบ / ผ่อนคลาย) | **1.0000** | 0.9000 | **0.9474** | 20 |
| **`LVHA`** (เครียด / โกรธ) | 0.7600 | **0.9500** | 0.8444 | 20 |
| **`LVLA`** (เศร้า / อ่อนล้า) | **1.0000** | 0.8500 | 0.9189 | 20 |
| **Macro Avg / Accuracy** | **0.9025** | **0.8875** | **0.8902** | **80** |

### 4.3 Embedded Charts
![Decision Tree Structure](./01-eeg-classification/outputs/decision_tree.png)

![Confusion Matrix Comparison](./01-eeg-classification/outputs/confusion_matrix.png)

![Bias-Variance Depth Curve](./01-eeg-classification/outputs/depth_curve.png)

![Feature Importance Comparison](./01-eeg-classification/outputs/feature_importance.png)

### 4.4 Interpretation of Decision Tree Split Rules (`depth=4, leaves=12`)
จากแผนภาพ [`decision_tree.png`](./01-eeg-classification/outputs/decision_tree.png) และไฟล์กฎ [`decision_tree_rules.txt`](./01-eeg-classification/outputs/decision_tree_rules.txt) (320 ตัวอย่างใน Train set, คลาสละ 80 ตัวอย่าง, ค่าตั้งต้น `gini = 0.75`):

1. **Root Split — `gamma_power <= 3.368`:**
   - แบ่งข้อมูลออกเป็น 2 ฝั่งเกือบสมบูรณ์ตามแกน **Arousal (ความตื่นตัว)**
   - **ฝั่งซ้าย (`True`, 159 ตัวอย่าง):** เกือบทั้งหมดเป็น **Low Arousal** (`HVLA = 79`, `LVLA = 77`, `LVHA = 3`, `HVHA = 0`)
   - **ฝั่งขวา (`False`, 161 ตัวอย่าง):** เกือบทั้งหมดเป็น **High Arousal** (`HVHA = 80`, `LVHA = 77`, `LVLA = 3`, `HVLA = 1`)
2. **กิ่งซ้าย (Low Arousal) — `O2 <= 2.605`:**
   - หาก **`O2 > 2.605`** (ท้ายทอยขวาเด่น — สงบ/ผ่อนคลาย): เช็กต่อที่ `O1 <= -2.234` หาก `O1 > -2.234` ทำนายเป็น **`HVLA`** บริสุทธิ์ (`78/78`, `gini = 0.0`)
   - หาก **`O2 <= 2.605`**: ใช้ **`beta_power <= 14.807`** กรองตัวอย่างที่มีเบต้าสูง (ซึ่งเป็น `LVHA` 2 แถว) ออกไป จากนั้นใช้ **`O1 <= 4.694`** แยก **`LVLA`** บริสุทธิ์ (`75/75`, `gini = 0.0`)
3. **กิ่งขวา (High Arousal) — `F4 <= 5.218`:**
   - หาก **`F4 <= 5.218`**: เช็กหน้าผากซ้าย **`F3 <= 1.320`**
     - กรณี `F3 > 1.320` (ซ้ายเด่น → อารมณ์เชิงลบ): ตรวจ **`alpha_power <= 8.719`** และทำนายเป็น **`LVHA`** (`74/74` ในใบหลัก, `gini = 0.0`)
     - กรณี `F3 <= 1.320`: ใช้ **`theta_power <= 11.310`** แยก **`HVHA`** (`8/8`) ออกจาก **`LVLA`** (`2/2` ที่คลื่น Theta สูง)
   - หาก **`F4 > 5.218`** (หน้าผากขวาเด่น → อารมณ์เชิงบวก): เช็กต่อด้วย `T8 <= 8.991` และ `O2 <= 14.418` โดยใบหลักทำนาย **`HVHA`** ได้บริสุทธิ์ (`69/69`, `gini = 0.0`)

กฎเหล่านี้สอดคล้องกับหลักประสาทวิทยาอย่างชัดเจน: **Gamma/Beta** สัมพันธ์กับระดับความตื่นตัว, **Occipital (`O1, O2`)** บ่งชี้ภาวะสงบผ่อนคลาย, **Frontal Asymmetry (`F4` vs `F3`)** บ่งชี้ขั้วอารมณ์บวก/ลบ, และ **Theta/Alpha** ช่วยเก็บรายละเอียดกรณีขอบเขตซ้อนทับ

---

## Step 5: Analysis & Discussion

### 5.1 Strengths & Weaknesses of Decision Tree
- **จุดเด่น (Strengths):**
  - **ตีความได้โปร่งใส (Explainable / White-Box):** แปลงเป็นกฎ If-Else ที่แพทย์ วิศวกร หรือผู้วิจัยตรวจสอบเหตุผลได้ทุกโหนด
  - **ไม่ไวต่อสเกลข้อมูล (Scale-Invariant):** ยืนยันจากผลทดลอง Scaled และ Unscaled ที่ได้ค่าเท่ากันทุกตัวเลข (`CV F1 = 0.9591`, `Test F1 = 0.8902`, `RMSE = 0.5123`, `ROC-AUC = 0.9518`)
  - **ทำงานเร็วและรองรับความไม่เชิงเส้น:** เทรนและทำนายระดับมิลลิวินาที และเลือกฟีเจอร์สำคัญได้ในตัว (`gamma_power`, `O2`, `F4`, `F3`, `beta_power`, `O1`)
- **จุดอ่อน (Weaknesses):**
  - **ความแปรปรวนสูง (High Variance / Overfitting):** ต้นไม้ที่ไม่จำกัดความลึก (`depth=6, leaves=16`) ทำ `Train F1 = 1.0000` แต่ `CV F1` ลดลงเป็น `0.9247 ± 0.0268` และเมื่อข้อมูลเปลี่ยนเพียงเล็กน้อยโครงสร้างจุดตัดอาจเปลี่ยนได้
  - **ขอบเขตแบบตั้งฉากแกน (Axis-Aligned Splits):** แยกความสัมพันธ์เชิงเส้นทแยงมุม (เช่น `F4 - F3` โดยตรง) ได้ไม่กระชับเท่าการสร้างฟีเจอร์โดเมนล่วงหน้าหรือใช้โมเดลเชิงเส้น/Ensemble
  - **ไม่เหมาะกับความน่าจะเป็นที่ละเอียด:** ค่า `predict_proba` เปลี่ยนแบบขั้นบันไดตามสัดส่วนตัวอย่างในโหนดใบ

### 5.2 Overfitting, Pruning & Generalization Limits
- เมื่อเพิ่ม `max_depth` จาก `1 → 3` ค่า `CV F1` พุ่งขึ้นเร็วและ `Test RMSE` ลดฮวบ แต่หลัง `depth = 4` ไปแล้ว `Train F1` แตะ `1.0000` ขณะที่ `CV F1` นิ่งหรือลดลง (ดู [`depth_curve.png`](./01-eeg-classification/outputs/depth_curve.png))
- การทำ **Pre-Pruning (`depth=4, leaves=12`)** ลดความแปรปรวนของ CV ลงเกือบ 40% (`std: 0.0268 → 0.0160`) และ **Top-10 MI + `depth=3`** ลด `std` เหลือเพียง `0.0126` พร้อมเพิ่ม `ROC-AUC` สูงสุดที่ **`0.9518`**
- **ข้อจำกัดสำคัญ:** ข้อมูล fallback เป็นข้อมูลสังเคราะห์จึงแยกคลาสได้สะอาดกว่าข้อมูล DEAP/Kaggle จริง และมีขนาด Test set 80 แถว (ผิด 1 แถวเปลี่ยน Accuracy `1.25%`) เมื่อนำไปใช้กับไฟล์จริงควรเสริม **Bandpass Filter (4–45 Hz)**, **Notch Filter (50/60 Hz)**, **ICA ลบ EOG**, การแบ่งแบบ **Subject-Wise (`GroupKFold`)** และการต่อยอดสู่ **Random Forest / Gradient Boosting**

### 5.3 Practical Real-World Applications
- **EEG / Brain-Computer Interface (BCI):** ระบบตรวจจับความเครียด ความง่วงขณะขับรถ หรือปรับระดับความยากของเกม/สื่อแบบเรียลไทม์ด้วยกฎที่อธิบายได้
- **Healthcare & Neurofeedback:** เครื่องมือช่วยคัดกรองภาวะเครียด วิตกกังวล คุณภาพการนอนหลับ และการประเมินผลการฝึกสมาธิ
- **Behavioral Analytics & UX / Neuromarketing:** วิเคราะห์การตอบสนองทางอารมณ์ (`Valence`/`Arousal`) ต่อสื่อ โฆษณา หรืออินเทอร์เฟซซอฟต์แวร์
- **Industrial & Energy Analytics:** นำไปป์ไลน์เดียวกันไปใช้จำแนกสัญญาณ ECG, อาการผิดปกติของเครื่องจักร และความผิดปกติของโหลดไฟฟ้าได้โดยตรง

---

## Step 6: GitHub Repository Usage & Push Workflow

### 6.1 Run Locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### 6.2 Using Real Kaggle EEG Files
- **แบบตารางปกติ:** วางไฟล์ที่มีคอลัมน์ป้ายกำกับ (`emotion_label`, `label`, หรือ `emotion`) ไว้ที่ `01-eeg-classification/data_raw/eeg_labeled.csv`
- **แบบ Channel × Time:** วางไฟล์ช่องสัญญาณราย trial และไฟล์ป้ายกำกับที่มีคำว่า `label` ในชื่อไฟล์ไว้ใน `01-eeg-classification/data_raw/` แล้วรัน `python main.py` (โฟลเดอร์ `data_raw/` และไฟล์ `*_raw.csv` ถูกข้ามใน `.gitignore`)

### 6.3 Push to GitHub (`Machine-Learning` / branch `main`)
```powershell
git add ML-03-Classification-Decision-Tree
git commit -m "Update ML-03-Classification-Decision-Tree (full EN/TH README and verified outputs)"
git push origin main
```
Repository: [https://github.com/nattapum21/Machine-Learning.git](https://github.com/nattapum21/Machine-Learning.git) (branch `main` — ไม่แก้ไข `README.md` ที่รากโปรเจกต์หรือโฟลเดอร์ `ML-02-*`)
