# ML-03-Classification-Decision-Tree

โปรเจกต์ขนาดกะทัดรัดสำหรับจำแนกอารมณ์จากสัญญาณคลื่นไฟฟ้าสมอง (**EEG**) ด้วย **Decision Tree Classifier** โดยอ้างอิงโครงสร้างชุดข้อมูล [Kaggle: `samnikolas/eeg-dataset`](https://www.kaggle.com/datasets/samnikolas/eeg-dataset), [`quands/eeg-dataset`](https://www.kaggle.com/datasets/quands/eeg-dataset) และ [`freshersstaff/eeg-emotion-and-stress-recognition-dataset`](https://www.kaggle.com/datasets/freshersstaff/eeg-emotion-and-stress-recognition-dataset) พร้อมตัวสร้างข้อมูลตัวอย่างสังเคราะห์ให้อัตโนมัติเมื่อยังไม่มีไฟล์ CSV ในเครื่อง

## Structure
```text
ML-03-Classification-Decision-Tree/
├── README.md
├── requirements.txt
├── main.py                              # รัน 01-eeg-classification/main.py
└── 01-eeg-classification/
    ├── load_data.py                     # โหลดไฟล์ EEG CSV หรือสร้างข้อมูลสังเคราะห์ (400 แถว)
    ├── main.py                          # แบ่งข้อมูลแบบไม่รั่ว, เติมค่าว่าง, เทรน Decision Tree, บันทึกผล
    ├── plot_result.py                   # สร้าง Flowchart, Confusion Matrix และกราฟ Decision Tree
    └── outputs/
        ├── metrics.csv
        ├── workflow_flowchart.png
        ├── confusion_matrix.png
        └── decision_tree.png
```

## Workflow
![EEG Classification Flowchart](./01-eeg-classification/outputs/workflow_flowchart.png)

1. **Input Data:** ใช้ 14 ช่องสัญญาณ EEG (`Fp1`–`O2`) และพลังงานคลื่น 5 ย่าน (`delta`, `theta`, `alpha`, `beta`, `gamma`) แบ่งเป็น 4 คลาสอารมณ์ (`HVHA`, `HVLA`, `LVHA`, `LVLA`)
2. **Leak-Free Split & Preprocess:** แบ่งข้อมูลแบบ `Stratified 80/20` (`Train = 320`, `Test = 80`) ก่อนเติมค่าว่างด้วยค่ามัธยฐาน (`SimpleImputer`) เพื่อป้องกัน Data Leakage
3. **Training:** เทรน `DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=2, random_state=42)`
4. **Evaluation:** ประเมินผลบน Test set และบันทึกตารางค่าชี้วัดไว้ที่ [`metrics.csv`](./01-eeg-classification/outputs/metrics.csv)

## Results

| Model | Data Source | Depth / Leaves | Accuracy | Precision | Recall | F1-score | RMSE |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| DecisionTreeClassifier | Synthetic Fallback | 4 / 12 | **0.8875** | **0.9025** | **0.8875** | **0.8902** | **0.5123** |

![Confusion Matrix](./01-eeg-classification/outputs/confusion_matrix.png)

![Decision Tree](./01-eeg-classification/outputs/decision_tree.png)

## Notes & Limitations
- เมื่อไม่มีไฟล์ CSV จริงในเครื่อง ระบบจะสร้างข้อมูลสังเคราะห์เพื่อให้รันทดลองได้ทันที หากต้องการใช้ข้อมูล Kaggle จริง ให้วางไฟล์ที่มีป้ายกำกับไว้ที่ `01-eeg-classification/data_raw/eeg_labeled.csv`
- ข้อมูล EEG จริงมีสัญญาณรบกวนและความแตกต่างระหว่างบุคคลสูงกว่าข้อมูลสังเคราะห์ จึงควรทำ Bandpass Filter, Artifact Removal และการแบ่งแบบ Subject-Wise Split เพิ่มเติม

## Usage
```powershell
pip install -r requirements.txt
python main.py
```
