# 🚀 Exoplanet Detection System (NASA Kepler Data)

## 📌 Overview
The **Exoplanet Detection System** is a machine learning–based application designed to identify potential exoplanets using data from NASA’s Kepler space telescope. The system analyzes astronomical observations and predicts whether a celestial object is a confirmed exoplanet candidate.

This project demonstrates the use of data science, machine learning pipelines, and a web-based interface to solve a real-world space science problem.

---

## 🎯 Project Objectives
- Detect exoplanets using Kepler observational data.
- Apply machine learning models for classification.
- Provide an interactive interface for predictions.
- Demonstrate ensemble learning techniques for improved accuracy.

---

## ✨ Features
✅ Predicts exoplanet candidates from input parameters  
✅ Uses multiple ML models for robust predictions  
✅ Ensemble (Voting) classifier for improved performance  
✅ Streamlit-based interactive web interface  
✅ Pretrained pipelines for fast predictions  
✅ Data preprocessing and feature engineering included  

---

## 🧠 Machine Learning Models Used
- LightGBM  
- XGBoost  
- CatBoost  
- Base ML Pipeline  
- Voting Classifier (Ensemble Model)  

These models were trained and saved as pipelines for quick deployment.

---

## 🗂 Dataset
**Source:** NASA Kepler Mission Data  
Contains astronomical measurements used to detect exoplanets.

---

## 🛠 Tech Stack

### Programming & Libraries
- Python
- Pandas & NumPy
- Scikit-learn
- LightGBM
- XGBoost
- CatBoost

### Interface
- Streamlit (Web App)

### Model Storage
- Pickle (.pkl pipelines)

---

## 📁 Project Structure

```
NASA-main/
│
├── app.py
├── functions.py
├── middleware.py
├── variables.py
│
├── trained/
│   ├── base_pipeline.pkl
│   ├── catboost_pipeline.pkl
│   ├── lightgbm_pipeline.pkl
│   ├── voting_pipeline.pkl
│   └── xgboost_pipeline.pkl
│
├── docs/
│   ├── Kepler.csv
│   └── KOI ML Model.ipynb
│
├── requirements.txt
└── streamlit.txt
```

---

## ⚙️ Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone <your-repo-link>
cd NASA-main
```

### 2️⃣ Create Virtual Environment (Optional)
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run the Application
```bash
streamlit run app.py
```

---

## 🚀 How to Use
1. Launch the Streamlit app.  
2. Enter the required astronomical parameters.  
3. Click **Predict**.  
4. The system will classify whether the object is a potential exoplanet.

---

## 📊 How It Works
1. User inputs astronomical parameters.  
2. Data is preprocessed using stored pipelines.  
3. Multiple ML models generate predictions.  
4. Voting classifier produces the final decision.  
5. Result is displayed in the web interface.

---

## 📈 Future Enhancements
- Improve model accuracy with deep learning techniques.
- Add visualization of star and orbit patterns.
- Deploy as a cloud-based web service.
- Integrate real-time astronomical datasets.

---

## 👩‍💻 Author
**Gayathri**  
B.Tech Computer Science Engineering  
Aspiring Data Scientist & Software Developer

---

## 📜 License
This project is for educational and research purposes.
