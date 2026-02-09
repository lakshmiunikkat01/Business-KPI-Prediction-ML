# Business KPI Prediction using Machine Learning

This project implements an end-to-end machine learning pipeline to predict a key business metric (Profit) using real-world retail data.  
It demonstrates the complete ML workflow including data preprocessing, exploratory data analysis, model experimentation, evaluation, and artifact management.

---

## Project Overview
Businesses rely on KPIs such as profit and sales to make informed decisions.  
In this project, machine learning models are trained to predict Profit based on historical business data, enabling data-driven insights and forecasting.

---

## Dataset
- Source: Kaggle (Superstore Sales Dataset)
- Type: Retail business data
- Target Variable: Profit
- Features: Sales, Quantity, Discount, and other numerical business attributes

The dataset is split into:
- Raw data: original downloaded dataset  
- Processed data: cleaned and transformed version used for modeling

---

## Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Git & GitHub


---

## Workflow
1. **Data Preprocessing**
   - Loaded raw data with encoding handling
   - Removed missing values and outliers
   - Selected numerical features
   - Saved cleaned dataset

2. **Exploratory Data Analysis (EDA)**
   - Correlation analysis
   - Distribution analysis of the target KPI
   - Saved visualizations for reporting

3. **Model Development**
   - Trained multiple machine learning models:
     - Linear Regression
     - Random Forest Regressor
     - Gradient Boosting Regressor

4. **Evaluation**
   - Evaluated models using RMSE
   - Selected best-performing model
   - Analyzed prediction errors
   - Saved trained model artifact

---

## Results
- The Random Forest model performed best based on RMSE.
- Error distribution analysis helped understand model prediction behavior.
- Final trained model was saved for reuse and evaluation.

---

## How to Run
From the project root directory:

pip install -r requirements.txt
python src/data_preprocessing.py
python src/eda.py
python src/train.py
python src/evaluate.py

---

## Project Structure
