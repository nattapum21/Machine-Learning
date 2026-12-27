# ML-03-Classification-Decision-Tree

โปรเจกต์ขนาดกะทัดรัดสำหรับ **EEG Emotion Classification ด้วย Decision Tree** อ้างอิงชุดข้อมูลจาก Kaggle: [`samnikolas/eeg-dataset`](https://www.kaggle.com/datasets/samnikolas/eeg-dataset), [`quands/eeg-dataset`](https://www.kaggle.com/datasets/quands/eeg-dataset) และ [`freshersstaff/eeg-emotion-and-stress-recognition-dataset`](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) พร้อมตัวสร้างข้อมูลตัวอย่างสังเคราะห์ให้อัตโนมัติเมื่อยังไม่มีไฟล์ CSV ในเครื่อง

## Project Structure
```text
ML-03-Classification-Decision-Tree/
├── README.md
├── requirements.txt
├── .gitignore
├── main.py                              # รัน 01-eeg-classification/main.py
└── 01-eeg-classification/
    ├── load_data.py                     # โหลดไฟล์ CSV (tabular หรือ channel×time) + fallback สังเคราะห์
    ├── main.py                          # Preprocessing, Feature Selection, Scaling, Train/Test & Metrics
    ├── plot_result.py                   # บันทึก Flowchart, Confusion Matrix และ Decision Tree PNG
    └── outputs/
        ├── metrics.csv
        ├── confusion_matrix.png
        ├── decision_tree.png
        └── workflow_flowchart.png
```

---

## Step 1: Grouping Concepts, Similarity & Factors Affecting Classification
- **การแบ่งกลุ่มและการจำแนก:** ข้อมูลที่มีป้ายกำกับ (**Labeled Data**) เช่น EEG, ECG, เครื่องจักร และระบบไฟฟ้า ช่วยให้โมเดลเรียนรู้ขอบเขตของแต่ละสถานะได้แม่นยำกว่าการจัดกลุ่มแบบไม่มีผู้สอน (Clustering)
- **ความคล้ายคลึง/ระยะห่าง:** วิธีเชิงระยะทางอย่าง Euclidean/Cosine อ่อนไหวต่อสเกลและมิติสูง แต่ **Decision Tree** ใช้การแบ่งเงื่อนไขทีละฟีเจอร์ (**Axis-Aligned Splits**) เพื่อลดค่าความไม่บริสุทธิ์ (`Gini Impurity`)
- **ปัจจัยที่มีผลต่อผลลัพธ์:**
  - **Binary vs. Multi-Class:** แบบ 2 คลาส (เช่น เครียด vs ปกติ) แยกได้ง่ายกว่าแบบ 4 คลาส (`HVHA`, `HVLA`, `LVHA`, `LVLA`)
  - **Subject Variability:** คลื่นสมองแต่ละคนมีค่าฐานต่างกัน ทำให้การนำไปใช้กับคนใหม่ท้าทายขึ้น
  - **Noise & Artifacts:** สัญญาณรบกวนจากการกระพริบตา (EOG) หรือกล้ามเนื้อ (EMG) ทำให้เกิดการแบ่งโหนดผิดพลาดได้

## Step 2: Data Preparation
- **Data Loading (`load_data.py`):** รองรับทั้งไฟล์ CSV แบบตารางปกติ และไฟล์แบบ **แถว = ช่องสัญญาณ EEG / คอลัมน์ = จุดเวลา** (สกัดพลังงานคลื่น FFT อัตโนมัติ) พร้อม fallback สังเคราะห์ **400 แถว** (14 ช่อง + 5 ย่านความถี่)
- **Leak-Free Split:** ลบแถวซ้ำและแบ่งข้อมูล `Stratified 80/20` (`Train = 320`, `Test = 80`) **ก่อน** ทำ Preprocessing เพื่อป้องกัน Data Leakage
- **Missing Value Handling:** เติมค่าว่างด้วย `SimpleImputer(strategy="median")` โดยคำนวณค่ามัธยฐานจาก Train set เท่านั้น
- **Feature Selection:** คัด **Top-10 ฟีเจอร์** ด้วย `mutual_info_classif` (fit บน Train set): `F4, gamma_power, beta_power, O2, alpha_power, O1, theta_power, F3, delta_power, Fp1`
- **Scaling:** ใช้ `StandardScaler` (fit บน Train set) กับโมเดลหลัก และใช้สำเนาข้อมูลค่าจริง (Unscaled) สำหรับวาดต้นไม้เพื่อให้อ่านค่าจุดตัดเป็นหน่วยจริงได้ง่าย

## Step 3: Algorithm & Python Implementation
ใช้ `DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=2, random_state=42)` จาก `scikit-learn`:
- คำนวณ `Gini Impurity` เพื่อเลือกฟีเจอร์และจุดตัดที่แยกคลาสอารมณ์ได้ดีที่สุดในแต่ละโหนด
- จำกัดความลึก `max_depth=4` และ `min_samples_leaf=2` เพื่อลดปัญหา Overfitting
- ทำนายคลาสบน Test set และบันทึกผลลัพธ์ลง `01-eeg-classification/outputs/`

## Step 4: Experimental Results
ตารางผลลัพธ์จาก [`metrics.csv`](./01-eeg-classification/outputs/metrics.csv):

| Model | Data Source | Selected Features | Depth / Leaves | Accuracy | Precision | Recall | F1-score | RMSE |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| DecisionTreeClassifier | Synthetic Fallback | 10 | 4 / 12 | **0.8875** | **0.9025** | **0.8875** | **0.8902** | **0.5123** |

![Confusion Matrix](./01-eeg-classification/outputs/confusion_matrix.png)

![Decision Tree](./01-eeg-classification/outputs/decision_tree.png)

## Step 5: Analysis & Discussion
- **ประสิทธิภาพ:** โมเดลคัดฟีเจอร์สำคัญทางประสาทวิทยา (`F3/F4`, `O1/O2` และคลื่นความถี่ทั้ง 5 ย่าน) ได้ครบถ้วน และทำได้ `Accuracy = 0.8875`, `F1-score = 0.8902` ด้วยต้นไม้ตื้นเพียง 4 ระดับ
- **ข้อจำกัด (Limitations):** ข้อมูล fallback เป็นข้อมูลสังเคราะห์จึงมีสัญญาณรบกวนน้อยกว่าข้อมูลจริงจาก Kaggle และต้นไม้เดี่ยวมีความแปรปรวนสูง (High Variance) เมื่อข้อมูลเปลี่ยนเล็กน้อย
- **การประยุกต์ใช้งานจริง (Applications):** ต่อยอดไปยังระบบ BCI ตรวจจับความเครียด/ความง่วง, ระบบคัดกรองคลื่นหัวใจ ECG, การเฝ้าระวังเครื่องจักร (Predictive Maintenance) และระบบวิเคราะห์โหลดไฟฟ้าได้โดยตรง

## Step 6: GitHub Upload & Usage
```powershell
pip install -r requirements.txt
python main.py
```
หากต้องการใช้ไฟล์ Kaggle EEG จริง ให้วางไฟล์ไว้ใน `01-eeg-classification/data_raw/` แล้วรัน `python main.py` (โฟลเดอร์ `data_raw/` ถูกข้ามใน `.gitignore`)

```powershell
git add ML-03-Classification-Decision-Tree
git commit -m "Update ML-03-Classification-Decision-Tree (01-eeg-classification)"
git push origin main
```
