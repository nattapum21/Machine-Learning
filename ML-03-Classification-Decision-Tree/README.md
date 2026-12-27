# ML-03-Classification-Decision-Tree

โปรเจกต์ **Step 1: EEG Emotion & Arousal Classification using Decision Tree** สำหรับการเรียนรู้แบบมีผู้สอน (**Supervised Classification**) บนสัญญาณคลื่นไฟฟ้าสมอง (**EEG**) ครบวงจรตั้งแต่การโหลดข้อมูล (รองรับทั้งไฟล์ CSV แบบตารางและแบบ `channel × time`), การเตรียมข้อมูลแบบป้องกัน **Data Leakage**, การคัดฟีเจอร์ด้วย **Mutual Information**, การปรับแต่งความลึกและการตัดแต่งกิ่ง (**Pre-Pruning & Minimal Cost-Complexity Pruning**), การประเมินผลทั้ง **Multi-Class (4 อารมณ์)** และ **Binary (High vs Low Arousal)** ไปจนถึงการตีความกฎ **If-Else** ทางประสาทวิทยา

---

## Project Structure & Dataset References

### Referenced Kaggle EEG Datasets (Lab 3)
1. **DEAP-based EEG Dataset (`samnikolas/eeg-dataset`):** [https://www.kaggle.com/datasets/samnikolas/eeg-dataset](https://www.kaggle.com/datasets/samnikolas/eeg-dataset)
2. **EEG Dataset (`quands/eeg-dataset`):** [https://www.kaggle.com/datasets/quands/eeg-dataset](https://www.kaggle.com/datasets/quands/eeg-dataset)
3. **EEG Emotion & Stress Recognition (`freshersstaff/eeg-emotion-and-stress-recognition-dataset`):** [https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset)

### Folder Layout
```text
ML-03-Classification-Decision-Tree/
├── README.md                                  # เอกสารหลัก (English headings + Thai explanations)
├── requirements.txt                           # pandas, numpy, scikit-learn, matplotlib, seaborn
├── .gitignore                                 # ข้ามแคช, .venv และไฟล์ raw dataset ขนาดใหญ่
├── main.py                                    # สคริปต์หลักเรียก 01-eeg-classification/main.py
└── 01-eeg-classification/
    ├── load_data.py                           # โหลด CSV (tabular / channel×time) + fallback สังเคราะห์
    ├── main.py                                # Pipeline เตรียมข้อมูล, CV, Pruning, Evaluation
    ├── plot_result.py                         # สร้างกราฟวิเคราะห์ทั้งหมด (ไม่มี mindmap)
    └── outputs/
        ├── workflow_flowchart.png             # แผนผังขั้นตอนการทำงานแบบเส้นตรง
        ├── confusion_matrix.png               # ตาราง Confusion Matrix (Baseline / Tuned / Binary)
        ├── decision_tree.png                  # โครงสร้างต้นไม้ตัดสินใจที่ดีที่สุด (หน่วยจริง)
        ├── depth_curve.png                    # กราฟ Bias-Variance Tradeoff & RMSE ตาม max_depth
        ├── feature_importance.png             # เปรียบเทียบ Split Importance กับ Mutual Information
        ├── metrics.csv                        # ตารางรวมผลทั้ง 6 การทดลอง
        ├── classification_report.csv          # รายงานผลรายคลาส (HVHA, HVLA, LVHA, LVLA)
        ├── feature_importance.csv             # คะแนนความสำคัญและ Mutual Information ของ 19 ฟีเจอร์
        ├── max_depth_curve.csv                # ค่าทดลองตามระดับความลึก max_depth = 1..None
        ├── ccp_pruning_path.csv               # เส้นทาง Minimal Cost-Complexity Pruning (ccp_alpha)
        └── decision_tree_rules.txt            # กฎการตัดสินใจแบบ If-Else ที่อ่านเข้าใจง่าย
```

![EEG Classification Workflow](./01-eeg-classification/outputs/workflow_flowchart.png)

---

## Step 1: Classification Concepts, Similarity & Key Factors

### 1.1 Importance of Classification on Labeled Behavioral Data
**Classification (การจำแนกประเภท)** คือการเรียนรู้ฟังก์ชันแมปปิ้ง $f: X \to y$ จากข้อมูลที่มีป้ายกำกับ (**Labeled Data**) เพื่อทำนายหมวดหมู่ของสัญญาณใหม่ ซึ่งมีบทบาทสำคัญในข้อมูลพฤติกรรมและเซนเซอร์เชิงเวลาหลายโดเมน:

| โดเมนข้อมูล | สัญญาณนำเข้า (Features) | ตัวอย่างป้ายกำกับ (Labels) | ประโยชน์เชิงประยุกต์ |
| --- | --- | --- | --- |
| **EEG (คลื่นไฟฟ้าสมอง)** | แรงดันไฟฟ้ารายขั้ว (µV) + PSD 5 ย่านความถี่ | `HVHA`, `HVLA`, `LVHA`, `LVLA` / เครียด vs ปกติ | ระบบ BCI, Affective Computing, ตรวจจับความง่วง/เครียด |
| **ECG (คลื่นไฟฟ้าหัวใจ)** | จังหวะ RR interval, QRS morphology | ปกติ (`Normal`), หัวใจเต้นผิดจังหวะ (`Arrhythmia`) | คัดกรองความเสี่ยงโรคหัวใจและเฝ้าระวังผู้ป่วย |
| **Machinery (เครื่องจักร)** | สัญญาณสั่นสะเทือน (Vibration), อุณหภูมิ, เสียง | ปกติ (`Healthy`), ตลับลูกปืนเสีย (`Bearing Fault`) | บำรุงรักษาเชิงพยากรณ์ (**Predictive Maintenance**) |
| **Power (ระบบไฟฟ้า)** | แรงดัน, กระแส, ความถี่, โหลดตามเวลา | โหลดปกติ, ไฟกระชาก, สายส่งผิดปกติ (`Fault`) | ป้องกันไฟดับและเพิ่มเสถียรภาพ Smart Grid |

### 1.2 Binary vs. Multi-Class Classification
| มิติการเปรียบเทียบ | Binary Classification (2 คลาส) | Multi-Class Classification (> 2 คลาส) |
| --- | --- | --- |
| **จำนวนคลาส** | 2 คลาส (`0` / `1`) | 3 คลาสขึ้นไป (ในงานนี้มี **4 คลาส**) |
| **ตัวอย่างในงาน EEG นี้** | ความตื่นตัว **สูง vs ต่ำ** (`High` = `HVHA/LVHA` vs `Low` = `HVLA/LVLA`) | **Russell's Circumplex 4 Quadrants** (`HVHA`, `HVLA`, `LVHA`, `LVLA`) |
| **ความยากของขอบเขต** | แยกเพียงหนึ่งมิติ (Arousal) ขอบเขตชัดเจนกว่า | ต้องแยกทั้ง Valence และ Arousal พร้อมกัน อาจสับสนคลาสใกล้เคียง |
| **ตัวชี้วัดที่ใช้** | Accuracy, Precision, Recall, F1, ROC-AUC, RMSE | Macro/Weighted Precision, Recall, F1, OvR ROC-AUC, Confusion Matrix, RMSE |

### 1.3 Similarity, Distance & Factors Affecting Outcomes
- **การจัดกลุ่มเชิงระยะทาง vs การแบ่งด้วยต้นไม้:** อัลกอริทึมเชิงระยะทาง (เช่น K-Means, k-NN) ใช้ **Euclidean / Manhattan / Cosine Distance** ซึ่งไวต่อหน่วยวัดและ outliers ส่วน **Decision Tree** ใช้การแบ่งแบบตั้งฉากแกน (**Axis-Aligned Recursive Partitioning**) ตามเงื่อนไข $x_j \le t$ ที่ลดความไม่บริสุทธิ์ของป้ายกำกับมากที่สุด จึง **ไม่ไวต่อสเกล (Scale-Invariant)** และตีความได้ง่าย
- **ปัจจัยหลักที่มีผลต่อประสิทธิภาพ:**
  1. **ชนิดของปัญหา (Binary vs Multi-Class):** ปัญหา Binary มักได้ F1 สูงกว่าและใช้ต้นไม้ตื้นกว่า Multi-Class
  2. **ความแตกต่างระหว่างบุคคล (Subject Variability):** ค่าฐานแอมพลิจูด EEG และความหนาแน่นคลื่น Alpha/Beta ต่างกันในแต่ละคน หากแบ่ง Train/Test แบบสุ่มจากคนเดียวกัน คะแนนมักสูงเกินจริงเมื่อเทียบกับผู้ทดลองคนใหม่ (**Subject-Wise Split**)
  3. **สัญญาณรบกวน (Noise & Artifacts):** การกระพริบตา (**EOG** บนขั้ว `Fp1, Fp2`), การเกร็งกล้ามเนื้อ (**EMG** บนขั้ว `T7, T8`) และค่าอิมพีแดนซ์สูง ทำให้เกิดจุดตัดหลอก (Spurious Splits)
  4. **ความลึกและ Overfitting:** ต้นไม้ที่ไม่จำกัดความลึกจะจำ noise ใน Train set จนสูญเสียความสามารถในการทำนายข้อมูลใหม่ (Variance สูง)

---

## Step 2: Data Preparation (Leak-Free Pipeline)

### 2.1 Dual-Format Data Loading (`01-eeg-classification/load_data.py`)
1. **Standard Tabular CSV:** ตรวจหา `01-eeg-classification/data_raw/eeg_labeled.csv`, `features_raw.csv` หรือ `eeg_emotion_deap.csv` โดยตัดคอลัมน์ `Unnamed:*`, metadata และคะแนนประเมินตนเอง (`valence, arousal, dominance, liking`) ออกจากฟีเจอร์เพื่อป้องกัน **Label Leakage**
2. **Channel-as-Rows / Time-as-Columns CSV:** รองรับโครงสร้างไฟล์ DEAP ที่ **แถว = ขั้วไฟฟ้า EEG, คอลัมน์ = จุดเวลา** ด้วย `load_channel_time_csv()` พร้อมคำนวณค่าเฉลี่ยต่อขั้วและสกัดพลังงานคลื่นความถี่ 5 ย่าน (**`delta`, `theta`, `alpha`, `beta`, `gamma`**) ด้วย **FFT PSD** แล้วจับคู่กับไฟล์ `*label*.csv`
3. **Compact Synthetic Fallback:** หากไม่พบไฟล์ CSV ในเครื่อง ระบบจะสร้างข้อมูลสังเคราะห์แบบ DEAP จำนวน **400 แถว × 19 ฟีเจอร์** (14 ขั้วไฟฟ้า `Fp1, AF3, F3, F4, AF4, Fp2, C3, Cz, C4, T7, T8, O1, Oz, O2` + 5 ย่านความถี่, 4 คลาสสมดุลคลาสละ 100 แถว) พร้อมฉีดค่าว่าง **24 ช่อง** ใน `Fp1`, `F4` และ `alpha_power` เพื่อทดสอบการเติมค่าว่างจริง

### 2.2 Strict Leak-Free Preprocessing Sequence (`01-eeg-classification/main.py`)
1. **Deduplication & Encoding:** ลบแถวซ้ำ (`400 → 400`) และแปลงป้ายกำกับ `HVHA, HVLA, LVHA, LVLA` ด้วย `LabelEncoder`
2. **Train/Test Split ก่อน Fit ตัวแปลงใด ๆ:** แบ่งแบบ `Stratified 80/20` (`Train = 320`, `Test = 80`, `random_state=42`)
3. **Missing Value Handling:** ใช้ `SimpleImputer(strategy="median")` โดยคำนวณค่ามัธยฐานจาก **Train set เท่านั้น** แล้วจึง `transform` ทั้ง Train/Test (เติมค่าว่างครบทั้ง 24 ช่อง)
4. **Outlier Clipping:** ใช้ `IQRClipper(factor=1.5)` คำนวณขอบ $[Q_1 - 1.5\cdot\text{IQR},\ Q_3 + 1.5\cdot\text{IQR}]$ จาก Train set เพื่อตัดสัญญาณ spike โดยไม่ดึงข้อมูลอนาคตมารั่ว
5. **Feature Selection (`mutual_info_classif`):** คำนวณค่า Mutual Information บน Train set และคัดเลือก **Top-10 ฟีเจอร์** ที่มีสารสนเทศเกี่ยวกับอารมณ์สูงสุด:
   `['F4', 'gamma_power', 'beta_power', 'O2', 'alpha_power', 'O1', 'theta_power', 'F3', 'delta_power', 'Fp1']`
   (ตัดขั้วที่ไม่มีสัญญาณจำแนกคลาส เช่น `C3, Cz, C4, T7, T8, Oz, AF3, AF4, Fp2` ออกได้เกือบทั้งหมด)
6. **Feature Scaling (`StandardScaler`):** Fit บน Train set เพื่อใช้เปรียบเทียบ **Scaled vs Unscaled** และพิสูจน์ว่า Decision Tree ไม่ขึ้นกับสเกลข้อมูล ขณะที่เก็บสำเนาข้อมูล **Unscaled** ไว้สร้างกราฟต้นไม้และกฎ If-Else เพื่อให้อ่านค่าจุดตัดเป็นหน่วยจริง (µV / Power)

---

## Step 3: Algorithm & Python Implementation

### 3.1 Mathematical Intuition of Decision Tree (CART)
`DecisionTreeClassifier` ของ `scikit-learn` ใช้อัลกอริทึม **CART** เลือกฟีเจอร์และจุดตัด $(j, t)$ ที่ให้ค่าความไม่บริสุทธิ์ถ่วงน้ำหนักหลังแบ่งต่ำที่สุด:

- **Gini Impurity** (ค่าเริ่มต้น เร็วและไวต่อคลาสใหญ่):
  $$G(m) = 1 - \sum_{k=1}^{K} p_{m,k}^{2}$$
- **Entropy / Log-Loss:**
  $$H(m) = -\sum_{k=1}^{K} p_{m,k} \log_2(p_{m,k})$$
- **Minimal Cost-Complexity Pruning (Post-Pruning):**
  $$R_{\alpha}(T) = R(T) + \alpha \, |T|$$
  โดย $R(T)$ คือความผิดพลาดรวมของโหนดใบ $|T|$ และ $\alpha \ge 0$ (`ccp_alpha`) คือค่าปรับความซับซ้อน ยิ่ง $\alpha$ สูง ต้นไม้ยิ่งถูกตัดให้เรียบง่ายขึ้น

### 3.2 Experimental Setup & Hyperparameter Selection
ใช้ **5-Fold Stratified Cross-Validation** บน Train set เปรียบเทียบ **6 การตั้งค่า**:
1. **Baseline Unpruned (All 19 Features):** `max_depth=None` (วัดอาการ Overfitting และความซับซ้อนสูงสุด)
2. **Pre-Pruned `depth=4` (All 19 Features):** จำกัด `max_depth=4`, `min_samples_leaf=2`
3. **CCP-Pruned (Top-10 MI):** เลือก `ccp_alpha = 0.012027` จาก `cost_complexity_pruning_path`
4. **Tuned Best (Scaled, Top-10 MI):** ค้นหากริด `criterion ∈ {gini, entropy}`, `max_depth ∈ {3, 4, 5, 6}`, `min_samples_leaf ∈ {1, 2, 4}` → ได้ **`criterion='gini', max_depth=3, min_samples_leaf=1`**
5. **Tuned Best (Unscaled, Top-10 MI):** ใช้พารามิเตอร์ชุดเดียวกันบนข้อมูลไม่ปรับสเกล (ตรวจสอบ Scale Invariance)
6. **Binary Arousal (High vs Low):** `criterion='entropy', max_depth=3, min_samples_leaf=2` เพื่อเปรียบเทียบ Binary vs Multi-Class

---

## Step 4: Experimental Results & Evaluation

### 4.1 Model Comparison Summary (`outputs/metrics.csv`)
| Model | Task | Features | Depth / Leaves | Train F1 | CV F1 (Mean ± Std) | Accuracy | Precision | Recall | F1-score | RMSE (Label) | RMSE (Prob) | ROC-AUC |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Unpruned** | Multi-Class | 19 | 6 / 16 | 1.0000 | 0.9247 ± 0.0268 | **0.9125** | 0.9190 | 0.9125 | **0.9139** | **0.4873** | **0.2092** | 0.9417 |
| **Pre-Pruned (`depth=4`)** | Multi-Class | 19 | 4 / 12 | 0.9813 | 0.9433 ± 0.0160 | 0.8875 | 0.9025 | 0.8875 | 0.8902 | 0.5123 | 0.2236 | 0.9405 |
| **CCP-Pruned (`α=0.0120`)** | Multi-Class | 10 | 3 / 6 | 0.9719 | 0.9590 ± 0.0126 | 0.8875 | 0.8940 | 0.8875 | 0.8882 | 0.5809 | 0.2334 | 0.9305 |
| **Tuned Best (Scaled)** | Multi-Class | 10 | **3 / 8** | 0.9781 | **0.9591 ± 0.0126** | 0.8875 | **0.9025** | 0.8875 | 0.8902 | 0.5123 | 0.2135 | **0.9518** |
| **Tuned Best (Unscaled)** | Multi-Class | 10 | **3 / 8** | 0.9781 | **0.9591 ± 0.0126** | 0.8875 | **0.9025** | 0.8875 | 0.8902 | 0.5123 | 0.2135 | **0.9518** |
| **Binary Arousal (High vs Low)** | Binary | 10 | **3 / 5** | 0.9969 | **0.9781 ± 0.0159** | **0.9750** | **0.9750** | **0.9750** | **0.9750** | **0.1581** | **0.1581** | **0.9750** |

> หมายเหตุเรื่อง **RMSE**: ในงาน Classification แสดงทั้ง **`RMSE (Label)`** (วัดระยะห่างเชิงตัวเลขระหว่างคลาสที่เข้ารหัส `0..3` กับค่าทำนาย) และ **`RMSE (Prob)`** (Root Mean Squared Error ของความน่าจะเป็น หรือ $\sqrt{\text{Brier Score}}$) ซึ่งสะท้อนคุณภาพการสอบเทียบความน่าเชื่อถือได้ตรงความหมายกว่า

### 4.2 Per-Class Report — Tuned Best Multi-Class (`outputs/classification_report.csv`)
| Emotion Quadrant | Precision | Recall | F1-score | Support |
| --- | ---: | ---: | ---: | ---: |
| **`HVHA`** (สุข / ตื่นเต้น) | 0.8500 | 0.8500 | 0.8500 | 20 |
| **`HVLA`** (สงบ / ผ่อนคลาย) | **1.0000** | 0.9000 | **0.9474** | 20 |
| **`LVHA`** (เครียด / โกรธ) | 0.7600 | **0.9500** | 0.8444 | 20 |
| **`LVLA`** (เศร้า / อ่อนล้า) | **1.0000** | 0.8500 | 0.9189 | 20 |
| **Macro Avg / Accuracy** | **0.9025** | **0.8875** | **0.8902** | **80** |

### 4.3 Embedded Evaluation Charts
![Confusion Matrix Comparison](./01-eeg-classification/outputs/confusion_matrix.png)

![Best Tuned Decision Tree](./01-eeg-classification/outputs/decision_tree.png)

![Bias-Variance Depth Curve](./01-eeg-classification/outputs/depth_curve.png)

![Feature Importance Analysis](./01-eeg-classification/outputs/feature_importance.png)

### 4.4 Readable Decision Rules (`outputs/decision_tree_rules.txt`)
```text
|--- gamma_power <= 3.368
|   |--- O2 <= 2.605
|   |   |--- beta_power <= 14.807  --> class: LVLA   (Low Arousal, Low Valence)
|   |   |--- beta_power >  14.807  --> class: LVHA
|   |--- O2 >  2.605
|   |   |--- O1 <= -2.234          --> class: LVHA
|   |   |--- O1 >  -2.234          --> class: HVLA   (Low Arousal, High Valence)
|--- gamma_power >  3.368
|   |--- F4 <= 5.218
|   |   |--- F3 <= 1.320           --> class: HVHA
|   |   |--- F3 >  1.320           --> class: LVHA   (High Arousal, Left Frontal Dominant)
|   |--- F4 >  5.218
|   |   |--- beta_power <= 5.570   --> class: HVLA
|   |   |--- beta_power >  5.570   --> class: HVHA   (High Arousal, Right Frontal Dominant)
```

---

## Step 5: Analysis & Discussion

### 5.1 Key Findings
1. **การคัดฟีเจอร์ + Pruning ลดความแปรปรวนได้ชัดเจน (CV Stability):** แม้ Baseline Unpruned (`depth=6, leaves=16`) จะได้ `Test F1 = 0.9139` บน test set เล็ก 80 แถว แต่มีอาการ Overfitting (`Train F1 = 1.0000`, `CV F1 = 0.9247 ± 0.0268`) ขณะที่ **Tuned Best (`depth=3, leaves=8`, Top-10 MI)** เพิ่ม **`CV F1` เป็น `0.9591 ± 0.0126`** (ส่วนเบี่ยงเบนมาตรฐานลดลงกว่าครึ่ง) เพิ่ม **`ROC-AUC` เป็น `0.9518`** และลดจำนวนโหนดใบลง **50% (`16 → 8`)**
2. **กฎที่ต้นไม้เรียนรู้สอดคล้องกับทฤษฎี EEG:**
   - **Root Node (`gamma_power <= 3.368`):** แยกกลุ่ม **Low Arousal (`HVLA/LVLA`)** ออกจาก **High Arousal (`HVHA/LVHA`)** ได้เกือบสมบูรณ์
   - **กิ่งซ้าย (`O2`, `O1`):** ใช้บริเวณท้ายทอย (**Occipital**) แยกความผ่อนคลาย `HVLA` ออกจาก `LVLA`
   - **กิ่งขวา (`F4`, `F3`):** ใช้ความไม่สมมาตรหน้าผากซ้าย–ขวา (**Frontal Asymmetry**) แยก `HVHA` (ขวาเด่น `F4 > 5.218`) ออกจาก `LVHA` (ซ้ายเด่น)
3. **การยืนยัน Scale Invariance:** โมเดล Scaled และ Unscaled ได้ผลลัพธ์ **เหมือนกันทุกตัวเลข** (`CV F1 = 0.9591`, `Test F1 = 0.8902`, `RMSE = 0.5123`, `ROC-AUC = 0.9518`) เพราะ Decision Tree เปรียบเทียบลำดับค่าภายในแต่ละฟีเจอร์เท่านั้น
4. **Binary vs Multi-Class:** การจำแนกแบบ **Binary Arousal (`High` vs `Low`)** ทำได้ `Accuracy = 0.9750`, `F1 = 0.9750`, `RMSE = 0.1581` (ผิดเพียง 2 จาก 80 ตัวอย่าง) เพราะแยกตามระดับพลังงาน Gamma/Beta ได้ตรงตัวกว่า Multi-Class ที่ต้องแยกทั้ง Arousal และ Valence พร้อมกัน (ซึ่งความสับสนหลักอยู่ที่ `HVHA ↔ LVHA` และ `LVLA → LVHA`)

### 5.2 Feature Importance Insights (`outputs/feature_importance.csv`)
| Rank | Feature | Selected (Top-10) | Tree Split Importance | Mutual Information |
| ---: | --- | :---: | ---: | ---: |
| 1 | `gamma_power` | Yes | **0.32131** | 0.60699 |
| 2 | `O2` | Yes | **0.31876** | 0.56044 |
| 3 | `F4` | Yes | **0.25930** | **0.63794** |
| 4 | `F3` | Yes | 0.06238 | 0.32468 |
| 5 | `beta_power` | Yes | 0.02542 | 0.56701 |
| 6 | `O1` | Yes | 0.01283 | 0.48405 |

### 5.3 Limitations
- **ข้อจำกัดของข้อมูล Fallback:** ชุดข้อมูลสังเคราะห์ไม่มีความแปรปรวนข้ามผู้ทดลอง (cross-subject drift) และสัญญาณรบกวนทางชีวภาพรุนแรงเท่าข้อมูล DEAP/Kaggle จริง จึงควรทดสอบร่วมกับ **Bandpass Filter (4–45 Hz)**, **Notch Filter (50/60 Hz)**, **ICA** และ **Subject-Wise Split (`GroupKFold`)** เมื่อใช้ไฟล์จริง
- **ความเปราะบางของต้นไม้เดี่ยว (High Variance):** การเปลี่ยนตัวอย่างฝึกเพียงเล็กน้อยอาจทำให้จุดตัดและโครงสร้างต้นไม้เปลี่ยนได้ → ขั้นถัดไปสามารถต่อยอดไปยัง **Random Forest**, **Extra Trees** หรือ **Gradient Boosting** เพื่อเพิ่มเสถียรภาพ
- **ขอบเขตแบบตั้งฉากแกน (Axis-Aligned Splits):** Decision Tree แยกความสัมพันธ์เชิงเส้นทแยงมุม (เช่น `F4 - F3` โดยตรง) ได้ไม่กระชับเท่าการสร้างฟีเจอร์ **Frontal Alpha Asymmetry** ล่วงหน้า
- **ขนาด Test Set:** ตัวอย่างทดสอบมี 80 แถว (คลาสละ 20 แถว) ทำให้การทายผิด 1 แถวเปลี่ยน Accuracy ถึง `1.25%` จึงควรอ้างอิง **5-Fold CV Mean ± Std** ควบคู่กันเสมอ

### 5.4 Real-World Applications
- **Brain-Computer Interface (BCI) & Affective Computing:** ระบบปรับสื่อ/เกม หรือแจ้งเตือนความเครียด–ความเหนื่อยล้าแบบเรียลไทม์ที่อธิบายกฎการตัดสินใจได้ (**Explainable AI**)
- **Healthcare & Neurofeedback:** ระบบช่วยคัดกรองความเครียด ภาวะวิตกกังวล หรือประเมินผลของการฝึกสมาธิผ่านสัญญาณ EEG/ECG
- **Industrial Predictive Maintenance & Smart Grid:** นำไปป์ไลน์เดียวกันไปใช้จำแนกความผิดปกติของเครื่องจักร (Vibration/Acoustic) และโหลดไฟฟ้า (Power Faults) ที่มีป้ายกำกับได้ทันที

---

## Step 6: GitHub Upload & Usage Instructions

### 6.1 Run Locally
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```

### 6.2 Using Real Kaggle EEG Files
- **แบบตารางปกติ:** วางไฟล์ที่มีคอลัมน์ป้ายกำกับ (`emotion_label`, `label`, หรือ `emotion`) ไว้ที่ `01-eeg-classification/data_raw/eeg_labeled.csv`
- **แบบ Channel × Time:** วางไฟล์ช่องสัญญาณราย trial และไฟล์ป้ายกำกับที่มีคำว่า `label` อยู่ในชื่อไฟล์ไว้ใน `01-eeg-classification/data_raw/` แล้วรัน `python main.py` (โฟลเดอร์ `data_raw/` และไฟล์ `*_raw.csv` ถูกข้ามไว้ใน `.gitignore`)

### 6.3 Push Subfolder to GitHub
```powershell
git add ML-03-Classification-Decision-Tree
git commit -m "Expand ML-03-Classification-Decision-Tree technical README and analysis"
git push origin main
```

---

## Summary
`ML-03-Classification-Decision-Tree` นำเสนอกระบวนการจำแนกคลื่นสมอง EEG ด้วย Decision Tree อย่างครบถ้วนและป้องกัน Data Leakage ตั้งแต่การโหลดหลายรูปแบบ, การเติมค่าว่าง, การคัดฟีเจอร์ MI, การปรับสเกล, การเปรียบเทียบ Unpruned / Pre-Pruned / CCP-Pruned / Binary Arousal จนถึงการตีความกฎ If-Else พร้อมกราฟและตารางผลลัพธ์ที่ตรวจสอบได้จริงใน `01-eeg-classification/outputs/`
