# AI-Smart-Energy-Usage-Bill-Predictor
# ⚡ Smart Energy AI Dashboard
### An AI-Powered System for Electricity Consumption Prediction, Bill Estimation & Energy Insights

This project is a complete *Machine Learning + Data Visualization + UI Dashboard* solution that helps users monitor, predict, and optimize their electricity usage.  
Users can upload their smart meter data, and the system automatically trains a model, predicts bills, displays energy trends, and provides smart recommendations.

---

## 🚀 Features

### 🔮 *1. Smart Bill Prediction*
- Predict next-day electricity consumption (KWH)
- Estimate bill using selected tariff rate
- Simulate savings (0–50%) to see reduced bill amount
- Uses ML models (Linear Regression & Random Forest)

### 📊 *2. Analytics Dashboard*
- Monthly consumption graph
- Monthly bill estimation chart
- Weather vs consumption patterns
- Automatic anomaly detection (last 30 days)

### 💡 *3. Smart Insights Engine*
- Personalized energy-saving tips based on weather conditions
- Cost efficiency comparison (current vs historical average bill)
- Alerts for abnormal usage patterns

### 📂 *4. CSV Upload System*
- Upload smart meter dataset
- Automatic preprocessing and model training
- No manual configuration required

---

## 🛠 Technologies Used

| Library | Purpose |
|--------|---------|
| *Pandas* | Data cleaning, preprocessing, time-series handling |
| *NumPy* | Numerical & mathematical computations |
| *Scikit-Learn* | Machine learning model training & evaluation |
| *Matplotlib* | Data visualization (graphs) |
| *Seaborn* | Enhanced statistical plots |
| *Gradio* | Web-based user interface/dashboard |

---

## 📁 Dataset Format (Required Columns)

Your CSV must include:

| Column | Description |
|--------|-------------|
| Timestamp | Date & time of energy reading |
| Electricity_Consumed | KWH consumed |
| Temperature | Ambient temperature |
| Humidity | Humidity percentage |
| Wind_Speed | Wind speed (km/h) |
| Anomaly_Label | Normal / Abnormal |

### Example Row:
---

## 🔧 How the System Works

1. User uploads the dataset (CSV)
2. Data is cleaned, resampled (daily/monthly), and processed
3. Two ML models are trained:
   - Linear Regression  
   - Random Forest Regressor  
4. Best model is selected automatically (based on MAE)
5. Dashboard enables:
   - Future consumption prediction  
   - Bill estimation  
   - Savings projection  
   - Historical graphs  
   - Alerts & recommendations  

---

## ▶ Installation & Run Instructions

### *1. Install dependencies*
```bash
pip install pandas numpy scikit-learn matplotlib seaborn gradio
---

## 🔧 How the System Works

1. User uploads the dataset (CSV)
2. Data is cleaned, resampled (daily/monthly), and processed
3. Two ML models are trained:
   - Linear Regression  
   - Random Forest Regressor  
4. Best model is selected automatically (based on MAE)
5. Dashboard enables:
   - Future consumption prediction  
   - Bill estimation  
   - Savings projection  
   - Historical graphs  
   - Alerts & recommendations  

---

## ▶ Installation & Run Instructions

### *1. Install dependencies*
```bash
pip install pandas numpy scikit-learn matplotlib seaborn gradio
python app.py
http://127.0.0.1:7860/
