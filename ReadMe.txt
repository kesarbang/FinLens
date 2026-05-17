Author : Kesar Bang

📁 Project Structure — only 4 files:

FinLens/
├── backend/
│   ├── app.py            ← Flask + all 4 ML algorithms
│   └── requirements.txt  ← pip install this
├── frontend/
│   └── index.html        ← full UI (open in browser)
└── README.md


🤖 ML Algorithms (all tested ✅):

| Algorithm | What it does |
|---|---|
| **Linear Regression** | Predicts next month's spend per category (with R² score + slope) |
| **Random Forest** | Classifies expense description → category (with confidence %) |
| **Isolation Forest** | Detects anomalous transactions (found 4 in the sample data) |
| **K-Means Clustering** | Groups months as Low / Moderate / High spending |


▶️ To run:
cd backend
pip install -r requirements.txt
python app.py          # starts on localhost:5000
