# Titanic Survival Analyst

An interactive, explainable machine learning web app that estimates a Titanic passenger's chance of survival from their ticket class, sex, age and fare.

**Live app:** https://ddskd-titanic-survival-ai.streamlit.app

## Screenshots

### Prediction with decision path
![Prediction tab](Titanic_app_images/prediction.png)

### What-if analysis
![What-if analysis](Titanic_app_images/What if analysis.png)

### Model insights
![Model insights](Titanic_app_images/Model insights.png)

## What it does
- Predicts survival probability and shows it on a gauge
- Explains the decision: the exact rules the passenger followed through the decision tree
- What-if analysis: how survival odds change with age and ticket class
- Model insights: feature importance and confusion matrix
- Friendly error messages if the model file is missing or the input fails

## Model
- Algorithm: Decision Tree Classifier (scikit-learn, `max_depth=4`, `random_state=42`)
- Data: Titanic dataset from seaborn, 714 passengers after dropping rows with missing age
- Split: 80% train / 20% test (stratified)
- Test accuracy: **79.7%** versus a **59.4%** baseline (always guessing "did not survive")
- Most important features: sex, ticket class, age, fare

## Tech stack
Python, pandas, scikit-learn, joblib, Streamlit, Plotly

## Run locally
```bash
git clone https://github.com/Deepika5409/titanic-streamlit-app.git
cd titanic-streamlit-app
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
- Small dataset and a single train/test split, so the accuracy is noisy
- 177 passengers with missing age were dropped
- Only four input features are used
- The model finds patterns in historical data; it does not explain why people survived

## Disclaimer
Educational example. It describes a historical dataset and is not advice.

## Author
Dupakuntla Durga Sri Krishna Deepika
