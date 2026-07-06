# ❤️ Heart Disease Prediction — VS Code Project

A simple machine learning project that trains 6 models to predict heart
disease, and shows the results in a Streamlit dashboard.

This is a rewritten, simplified version of your original Colab notebook —
made to run locally in VS Code (no Colab, no ngrok needed).

## Project structure

```bash
heart_disease_project/
├── data/
│   └── heart_disease_cleaned.csv     <- put your dataset here (see below)
├── notebook/
│   └── heart_disease_analysis.ipynb  <- same project as a Jupyter notebook
├── outputs/                          <- created automatically after training
├── train_model.py                    <- trains all 6 models, saves results
├── app.py                            <- Streamlit dashboard
├── requirements.txt
└── README.md
```

## 1. Add your dataset

Put your `heart_disease_cleaned.csv` file inside the `data/` folder.
The code expects these 14 columns:

```
age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang,
oldpeak, slope, ca, thal, target
```

## 2. Set up the environment (in VS Code's terminal)

```bash
# create a virtual environment
python -m venv venv

# activate it
venv\Scripts\activate        # Windows
source venv/bin/activate     # macOS / Linux

# install the required packages
pip install -r requirements.txt
```

In VS Code: open the folder, press `Ctrl+Shift+P` → **Python: Select
Interpreter** → pick the `venv` you just created.

## 3. Train the models

```bash
python train_model.py
```

This will:
- load and clean the data
- train 6 models (Random Forest, KNN, Naive Bayes, Logistic Regression, SVM, XGBoost)
- save graphs, results, and the best model into the `outputs/` folder

## 4. Launch the dashboard

```bash
streamlit run app.py
```

This opens a browser tab with:
- a table comparing all 6 models
- cross-validation results
- correlation heatmap, boxplot, confusion matrices, ROC curve
- a form where you can enter patient details and get a live prediction

## 5. The notebook version

If you prefer working in a notebook, open
`notebook/heart_disease_analysis.ipynb` in VS Code (with the Jupyter
extension installed) or in Jupyter Lab. It does the exact same steps as
`train_model.py`, just split into cells with explanations, and it also
writes its results into `outputs/` so the Streamlit app works either way.

## ⚠️ Security note

Your original notebook had a real **ngrok auth token** hard-coded in
plain text in a couple of cells. That token is now exposed (it was visible
in the file you uploaded). I did **not** carry it over into this project —
local Streamlit doesn't need it at all. If that token is still active,
go to your ngrok dashboard and regenerate/revoke it so nobody else can
use it.

## Notes on the simplification

Compared to the original notebook, this version:
- removes the polynomial feature engineering step (kept it simple)
- removes `RandomizedSearchCV` hyperparameter tuning (models use sensible
  default settings instead)
- removes the Colab/ngrok/threading code used to run Streamlit inside
  Colab — you just run `streamlit run app.py` normally in VS Code
- keeps the same 6 models, the same metrics, and the same overall flow,
  just written in plain, step-by-step code with comments
