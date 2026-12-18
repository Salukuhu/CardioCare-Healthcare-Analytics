\# 💚 CardioCare – Healthcare Analytics \& Predictive Intelligence



\*\*CardioCare\*\* is an interactive healthcare analytics platform developed using Python, Machine Learning and Streamlit. It explores cardiovascular health data, identifies patient patterns and predicts the likelihood of heart disease using trained machine learning models.



\## 🚀 Project Features



\- \*\*Interactive Dashboard:\*\* Explore patient demographics, health indicators and cardiovascular data through interactive visualizations.

\- \*\*Patient Analysis:\*\* Enter patient health parameters to generate model-based predictions.

\- \*\*Machine Learning Models:\*\* Compare Logistic Regression and Random Forest classifiers.

\- \*\*Model Explainability:\*\* Use SHAP (SHapley Additive exPlanations) to understand individual prediction contributions.

\- \*\*Data Insights:\*\* Explore feature distributions, descriptive statistics and correlation patterns.

\- \*\*Model Performance:\*\* View available model evaluation metrics.

## Dataset

This project uses the Heart Disease dataset from the UCI Machine Learning Repository.

- Source: [UCI Heart Disease Dataset](https://archive.ics.uci.edu/dataset/45/heart+disease)
- Dataset: Cleveland Heart Disease subset
- Original dataset citation: Janosi et al. (1989)
- License: CC BY 4.0

\## 🧠 Machine Learning



Two classification models are integrated into CardioCare:



1\. Logistic Regression

2\. Random Forest (200 estimators)



SHAP is used to explain how individual patient features contribute towards the model's positive or negative prediction.



\## 🛠️ Technology Stack



| Category | Technologies |

|---|---|

| Programming | Python |

| Data Analysis | Pandas, NumPy |

| Machine Learning | Scikit-learn |

| Explainable AI | SHAP |

| Visualization | Plotly, Matplotlib |

| Application | Streamlit |

| Model Storage | Joblib |



\## 📁 Project Structure



```text

CardioCare/

│

├── data/

│   └── heart.csv

│

├── frontend/

│   └── app.py

│

├── models/

│   ├── logistic\_regression.pkl

│   └── random\_forest.pkl

│

├── notebooks/

│   └── 01\_dataset\_exploration.ipynb

│

├── .gitignore

├── requirements.txt

└── README.md

```



\## ⚙️ Installation \& Setup



\### 1. Clone the repository



```bash

git clone [https://github.com/Salukuhu/CardioCare-Healthcare-Analytics]
```



\### 2. Navigate to the project directory



```bash

cd CardioCare-Healthcare-Analytics

```



\### 3. Install dependencies



```bash

pip install -r requirements.txt

```



\### 4. Run the application



```bash

streamlit run frontend/app.py

```



\## 🔍 Explainable AI with SHAP



CardioCare integrates SHAP to provide insight into individual Random Forest predictions.



The SHAP waterfall visualization highlights:

\- Features pushing predictions towards the positive class.

\- Features pushing predictions away from the positive class.

\- The contribution of individual patient parameters.



\## 👩‍💻 Developer



\*\*Saloni Behera\*\*  

Biotechnology Undergraduate | Healthcare Analytics | Machine Learning



\*Designed \& Developed by Saloni Behera\*



\## ⚠️ Disclaimer



CardioCare is an academic and educational prototype. Its predictions are not clinically validated and must not be used as a substitute for professional medical diagnosis or treatment.

