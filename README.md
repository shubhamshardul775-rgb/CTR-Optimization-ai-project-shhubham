# Predictive Modeling for Click-Through Rate Optimization — ConnectSphere Digital
**Files included:**
- `report.pdf` — Project report ready for submission.
- `ctr_project.py` — Complete, runnable Python script that trains Logistic Regression and Random Forest models, evaluates them, and saves figures and metrics.
- `README.md` — This file with instructions.

## Dataset
This project uses the classic **Advertising** dataset with columns such as:
- `Daily Time Spent on Site`, `Age`, `Area Income`, `Daily Internet Usage`, `Ad Topic Line`, `City`, `Male`, `Clicked on Ad`

You can download a copy from Kaggle (example dataset title: "Advertising.csv") or use the provided course dataset link if your instructor supplied one.
- Kaggle example dataset: https://www.kaggle.com/datasets/zhangluyuan/advertising  *(search for "Advertising" dataset)*

**Place the dataset file `Advertising.csv` in the same folder as `ctr_project.py` before running.**

## How to run
1. Make sure you have Python 3.8+ and the required packages installed. You can install dependencies with:
```
pip install -r requirements.txt
```
(If `requirements.txt` is not present, install the common libraries: pandas, numpy, scikit-learn, matplotlib, seaborn, joblib)

2. Run the script:
```
python ctr_project.py
```
This will:
- Load `Advertising.csv`
- Preprocess data
- Train Logistic Regression and Random Forest models
- Save evaluation metrics to `metrics.txt`
- Save figures (confusion_matrix.png, roc_curves.png, feature_importance.png)
- Save trained models `logreg_model.joblib` and `rf_model.joblib` (optional)

## Deliverables you can submit
- `report.pdf` (already included) — contains the project write-up, methodology and instructions for reproducing results.
- `ctr_project.py` — include this code file (or convert to Jupyter Notebook) and a GitHub link if required.
- Figures produced by running the script (optional: re-generate and insert into the PDF if you want the actual figures inside the PDF).

---
If you'd like, I can now:
- Convert `ctr_project.py` into a Jupyter Notebook (.ipynb) for easier demonstration and inline plots.
- Re-generate `report.pdf` with actual model figures once you upload the dataset or allow me to fetch it.