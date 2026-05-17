from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import LabelEncoder
from sklearn.cluster import KMeans
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

DEFAULT_EXPENSES = [
    {"date":"2025-01-10","desc":"Zomato order","cat":"Food","amt":450},
    {"date":"2025-01-12","desc":"Uber ride","cat":"Transport","amt":180},
    {"date":"2025-01-15","desc":"Grocery","cat":"Food","amt":1200},
    {"date":"2025-01-17","desc":"Netflix","cat":"Entertainment","amt":499},
    {"date":"2025-01-20","desc":"Electricity","cat":"Utilities","amt":1400},
    {"date":"2025-01-22","desc":"Medicine","cat":"Health","amt":320},
    {"date":"2025-01-25","desc":"Cafe lunch","cat":"Food","amt":380},
    {"date":"2025-02-02","desc":"Bus pass","cat":"Transport","amt":600},
    {"date":"2025-02-05","desc":"Amazon","cat":"Shopping","amt":1800},
    {"date":"2025-02-08","desc":"Movie tickets","cat":"Entertainment","amt":600},
    {"date":"2025-02-10","desc":"Swiggy","cat":"Food","amt":520},
    {"date":"2025-02-12","desc":"Course fee","cat":"Education","amt":999},
    {"date":"2025-02-15","desc":"Dinner out","cat":"Food","amt":950},
    {"date":"2025-02-18","desc":"Ola cab","cat":"Transport","amt":220},
    {"date":"2025-02-20","desc":"Clothes","cat":"Shopping","amt":2200},
    {"date":"2025-02-22","desc":"Internet bill","cat":"Utilities","amt":799},
    {"date":"2025-02-25","desc":"Gym","cat":"Health","amt":1500},
    {"date":"2025-03-01","desc":"Swiggy weekend","cat":"Food","amt":680},
    {"date":"2025-03-05","desc":"Petrol","cat":"Transport","amt":1200},
    {"date":"2025-03-08","desc":"Flipkart","cat":"Shopping","amt":3200},
    {"date":"2025-03-12","desc":"Restaurant","cat":"Food","amt":1100},
    {"date":"2025-03-15","desc":"Spotify","cat":"Entertainment","amt":119},
    {"date":"2025-03-18","desc":"Books","cat":"Education","amt":450},
    {"date":"2025-03-22","desc":"Doctor visit","cat":"Health","amt":500},
    {"date":"2025-03-25","desc":"Transport monthly","cat":"Transport","amt":1800},
    {"date":"2025-03-28","desc":"Zomato binge","cat":"Food","amt":4200},
    {"date":"2025-04-02","desc":"Grocery","cat":"Food","amt":1350},
    {"date":"2025-04-05","desc":"Uber","cat":"Transport","amt":250},
    {"date":"2025-04-08","desc":"Shopping spree","cat":"Shopping","amt":5500},
    {"date":"2025-04-10","desc":"Electricity","cat":"Utilities","amt":1600},
    {"date":"2025-04-12","desc":"Cafe","cat":"Food","amt":420},
    {"date":"2025-04-15","desc":"Gym renewal","cat":"Health","amt":2000},
    {"date":"2025-04-18","desc":"Online course","cat":"Education","amt":1499},
    {"date":"2025-04-20","desc":"Movie + dinner","cat":"Entertainment","amt":1200},
]

BUDGETS = {
    "Food":3000,"Transport":2000,"Shopping":2500,
    "Entertainment":1500,"Utilities":1800,"Health":1000,
    "Education":1200,"Other":800
}

def prepare_df(expenses):
    df = pd.DataFrame(expenses)
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.to_period('M').astype(str)
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    return df

# 1. LINEAR REGRESSION — predict next month spend
@app.route('/api/predict', methods=['POST'])
def predict_spending():
    data = request.json or {}
    expenses = data.get('expenses', DEFAULT_EXPENSES)
    df = prepare_df(expenses)
    months_order = sorted(df['month'].unique())
    month_idx = {m:i for i,m in enumerate(months_order)}
    results = {}
    for cat in df['cat'].unique():
        cat_df = df[df['cat']==cat].groupby('month')['amt'].sum().reset_index()
        cat_df['month_num'] = cat_df['month'].map(month_idx)
        if len(cat_df) >= 2:
            X = cat_df[['month_num']].values
            y = cat_df['amt'].values
            model = LinearRegression()
            model.fit(X, y)
            next_num = max(month_idx.values()) + 1
            predicted = max(0, round(float(model.predict([[next_num]])[0])))
            slope = float(model.coef_[0])
            results[cat] = {
                "predicted_next_month": predicted,
                "trend": "increasing" if slope>50 else ("decreasing" if slope<-50 else "stable"),
                "slope": round(slope,2),
                "r2_score": round(model.score(X,y),2),
                "history": cat_df[['month','amt']].to_dict('records')
            }
    return jsonify({"predictions":results,"algorithm":"Linear Regression"})

# 2. RANDOM FOREST — classify expense to category
@app.route('/api/classify', methods=['POST'])
def classify_expense():
    data = request.json or {}
    expenses = data.get('expenses', DEFAULT_EXPENSES)
    desc_to_classify = data.get('description','')
    df = prepare_df(expenses)
    df['desc_len'] = df['desc'].str.len()
    df['word_count'] = df['desc'].str.split().str.len()
    le = LabelEncoder()
    df['cat_encoded'] = le.fit_transform(df['cat'])
    X = df[['amt','desc_len','word_count']].values
    y = df['cat_encoded'].values
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X, y)
    importances = {
        'Amount': round(float(clf.feature_importances_[0]),3),
        'Desc Length': round(float(clf.feature_importances_[1]),3),
        'Word Count': round(float(clf.feature_importances_[2]),3),
    }
    result = {}
    if desc_to_classify:
        amt_guess = data.get('amount', 500)
        proba = clf.predict_proba([[amt_guess, len(desc_to_classify), len(desc_to_classify.split())]])[0]
        top3 = np.argsort(proba)[::-1][:3]
        result = {
            'prediction': le.inverse_transform([top3[0]])[0],
            'confidence': round(float(proba[top3[0]])*100,1),
            'top3': [{"category":le.inverse_transform([i])[0],"probability":round(float(proba[i])*100,1)} for i in top3]
        }
    return jsonify({"algorithm":"Random Forest Classifier","feature_importances":importances,"classification_result":result,"n_trees":50})

# 3. ISOLATION FOREST — detect anomalous transactions
@app.route('/api/anomalies', methods=['POST'])
def detect_anomalies():
    data = request.json or {}
    expenses = data.get('expenses', DEFAULT_EXPENSES)
    df = prepare_df(expenses)
    X = df[['amt','day_of_week','day_of_month']].values
    iso = IsolationForest(contamination=0.1, random_state=42)
    df['anomaly'] = iso.fit_predict(X)
    df['anomaly_score'] = iso.score_samples(X)
    anomalies = df[df['anomaly']==-1][['date','desc','cat','amt','anomaly_score']].copy()
    anomalies['date'] = anomalies['date'].dt.strftime('%Y-%m-%d')
    anomalies['anomaly_score'] = anomalies['anomaly_score'].round(3)
    anomalies = anomalies.sort_values('anomaly_score').head(5)
    normal = df[df['anomaly']==1]['amt'].describe()
    return jsonify({
        "algorithm":"Isolation Forest",
        "total_transactions":len(df),
        "anomalies_found":len(anomalies),
        "anomalies":anomalies.to_dict('records'),
        "normal_avg":round(float(normal['mean']),2),
        "normal_std":round(float(normal['std']),2)
    })

# 4. K-MEANS — cluster months by spending behaviour
@app.route('/api/clusters', methods=['POST'])
def cluster_spending():
    data = request.json or {}
    expenses = data.get('expenses', DEFAULT_EXPENSES)
    df = prepare_df(expenses)
    monthly = df.groupby(['month','cat'])['amt'].sum().unstack(fill_value=0).reset_index()
    months = monthly['month'].values
    X = monthly.drop('month',axis=1).values
    if len(X) < 3:
        return jsonify({"error":"Need at least 3 months of data"})
    k = min(3, len(X))
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    totals = [(i, float(X[labels==i].sum(axis=1).mean())) for i in range(k)]
    totals.sort(key=lambda x:x[1])
    names = ["Low Spending","Moderate Spending","High Spending"]
    label_map = {orig:names[rank] for rank,(orig,_) in enumerate(totals)}
    result = [{"month":m,"cluster":int(labels[i]),"cluster_name":label_map[int(labels[i])],"total":round(float(X[i].sum()))} for i,m in enumerate(months)]
    return jsonify({"algorithm":"K-Means Clustering","k":k,"months":result,"inertia":round(float(kmeans.inertia_),2)})

# 5. FULL ANALYSIS — health score + budget status
@app.route('/api/analyze', methods=['POST'])
def full_analysis():
    data = request.json or {}
    expenses = data.get('expenses', DEFAULT_EXPENSES)
    df = prepare_df(expenses)
    cat_totals = df.groupby('cat')['amt'].sum().to_dict()
    budget_status = {}
    for cat,total in cat_totals.items():
        b = BUDGETS.get(cat,1000)
        budget_status[cat] = {"spent":round(total),"budget":b,"pct":round(total/b*100,1),"status":"over" if total>b else ("warning" if total>b*0.8 else "ok")}
    over = sum(1 for v in budget_status.values() if v['status']=='over')
    score = max(20, 100-(over*18))
    return jsonify({"monthly_totals":df.groupby('month')['amt'].sum().to_dict(),"category_totals":{k:round(v) for k,v in cat_totals.items()},"budget_status":budget_status,"health_score":score,"total_transactions":len(df),"total_spent":round(float(df['amt'].sum()))})

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({"status":"ok","message":"FinLens ML Backend running"})

if __name__ == '__main__':
    print("🚀 FinLens ML Backend on http://localhost:5000")
    app.run(debug=True, port=5000)