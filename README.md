# 🎓 Student Academic Diagnostics & Planner

An end-to-end **AI/ML-based Student Performance Prediction & Academic Diagnostics** project built with Python, Scikit-Learn, XGBoost, Streamlit, and a static HTML/CSS/JS frontend deployed on Vercel.

---

## Live Links
- **GitHub Repository:** https://github.com/pawanirastogi111-max/Student-Performance
- **Vercel Live Demo:** https://student-performance-sandy-ten.vercel.app

---

## Features
- **Real-Time Performance Prediction:** Uses a trained & gzip-compressed **Random Forest Regressor** (`model_compressed.pkl.gz`) with `StandardScaler` (`scaler.pkl`) to forecast exam scores from study habits, screen time, sleep, and mental well-being.
- **Eligibility & Risk Classification:** Automatically classifies students into 4 states using academic (`>= 33%`) and attendance (`>= 75%`) thresholds:
  - `ELIGIBLE & PASSED`
  - `DETAINED (Low Attendance)`
  - `FAILED (Academic Shortage)`
  - `FAILED & DETAINED`
- **AI Consultation & Roadmap:** Rule-based diagnostics covering attendance shortfall, sleep deficiency, leisure screen time, caffeine-sleep balance, and daily exercise.
- **Cohort Explorer:** Interactive scatter plot, histogram, summary KPIs, and raw records preview (`df.head(100)`) on the 5,000-record dataset.
- **Complete ML Notebook:** [`Student_Performance_Analysis.ipynb`](Student_Performance_Analysis.ipynb) covering data loading, `df.head()`, `df.tail()`, `df.shape`, `df.info()`, `df.describe()`, `df.isnull().sum()`, duplicate checks, EDA visualizations, feature engineering, encoding, scaling, and model comparison.

---

## Dataset Overview
- **File:** `ultimate_student_productivity_dataset_5000.csv`
- **Shape:** `5,000 rows × 21 columns`
- **Missing Values:** `0` | **Duplicates:** `0`
- **Key Features:** `age`, `gender`, `academic_level`, `study_hours`, `self_study_hours`, `online_classes_hours`, `social_media_hours`, `gaming_hours`, `sleep_hours`, `screen_time_hours`, `exercise_minutes`, `caffeine_intake_mg`, `part_time_job`, `upcoming_deadline`, `internet_quality`, `mental_health_score`
- **Engineered / Target Metrics:** `focus_index`, `burnout_level`, `productivity_score`, `exam_score`

> **Note on Synthetic Dataset:** This dataset is synthetically generated (`np.random.seed(42)`) with defined correlations simulating student behavior. Because `exam_score` is linearly derived from `productivity_score`, `focus_index`, and `study_hours` (which are also present in the feature matrix), validation R² scores approach `1.00`.

---

## Exploratory Data Analysis (EDA)

### 1. Exam Score Distribution
![Exam Score Distribution](Figure_1.png)

### 2. Study Hours vs Exam Score
![Study Hours vs Exam Score](student.png)

### 3. Feature Correlation Heatmap
![Feature Correlation Heatmap](student%20p.png)

**Top Correlations with `exam_score`:**
| Feature | Pearson Correlation (`r`) |
|---|---:|
| `productivity_score` | `+0.9945` |
| `focus_index` | `+0.9790` |
| `study_hours` | `+0.7992` |
| `sleep_hours` | `+0.3670` |
| `mental_health_score` | `+0.2640` |
| `burnout_level` | `-0.4003` |
| `screen_time_hours` | `-0.2979` |

---

## Model Performance Comparison (80/20 Train-Test Split)

| ML Algorithm | R² Score | MAE | RMSE |
|---|---:|---:|---:|
| Linear Regression | 1.00 | 0.00 | 0.00 |
| **Random Forest Regressor (Deployed)** | **1.00** | **0.16** | **0.22** |
| XGBoost Regressor | 1.00 | 0.18 | 0.24 |

Model compression via `joblib` + gzip reduced the Random Forest artifact to **`model_compressed.pkl.gz`** (~8.88 MB) for smooth cloud deployment.

---

## Project Structure

```text
Student-Performance/
├── Student_Performance_Analysis.ipynb   # Full EDA & ML Jupyter Notebook (df.head, info, describe, models)
├── student performance.py               # Standalone Python training & EDA script
├── app.py                               # Streamlit ML Dashboard (loads real Random Forest model)
├── compress.py                          # Gzip compression script for the trained model
├── model_compressed.pkl.gz              # Compressed Random Forest model
├── scaler.pkl                           # Fitted StandardScaler object
├── ultimate_student_productivity_dataset_5000.csv  # 5,000-record dataset
├── index.html                           # Vercel static frontend
├── style.css                            # Styling for Vercel frontend
├── script.js                            # Client-side logic & Chart.js visuals (Vercel)
├── vercel.json                          # Vercel deployment configuration
├── requirements.txt                     # Python dependencies for Streamlit Cloud
├── .streamlit/config.toml               # Streamlit configuration
├── Figure_1.png                         # Exam Score Distribution plot
├── student.png                          # Study Hours vs Exam Score plot
├── student p.png                        # Feature Correlation Heatmap
└── README.md                            # Project documentation
```

> **Note:** The Vercel static web app (`index.html`/`script.js`) provides an instant client-side preview using equivalent equations and Chart.js visuals, while the Streamlit app (`app.py`) executes live inference using the trained Random Forest model (`model_compressed.pkl.gz`) and `scaler.pkl`.

---

## How to Run Locally

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit Dashboard
```bash
streamlit run app.py
```

### 3. Re-run Training & EDA Script (Optional)
```bash
python "student performance.py"
```

### 4. Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io
2. Select repository: `pawanirastogi111-max/Student-Performance`
3. Branch: `main` | Main file path: `app.py`
4. Click **Deploy**

---

## Team
- **Shreyansh Tiwari** (Team Leader)
- **Aditya Singh**
- **Pawni Rastogi**

**Department of Computer Science and Engineering (AI-ML)**  
United College of Engineering and Research (UCER), Naini, Prayagraj  
Affiliated to Dr. A.P.J. Abdul Kalam Technical University (AKTU), Lucknow
