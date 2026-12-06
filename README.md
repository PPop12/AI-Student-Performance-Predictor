# AI Student Performance Predictor

A beginner-friendly machine-learning project. It trains a regression model on the
UCI Student Performance mathematics dataset and provides a small Streamlit app
for exploring estimated final grades.

## Important
This is an educational prototype, not a validated tool for making decisions
about students. The dataset is historical and comes from two Portuguese schools.
Predictions can be inaccurate and should not be used to label or rank people.

## Requirements
- Python 3.10 or newer
- Internet connection for the first training run (to download the public dataset)

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py train.py
py -m streamlit run app.py
```

If PowerShell blocks activation, you can skip activation and use:
```powershell
py -m pip install -r requirements.txt
py train.py
py -m streamlit run app.py
```

Open the local address Streamlit prints in the terminal.

## What the code does
1. `train.py` downloads and reads the UCI CSV file.
2. It selects 10 input columns and uses `G3` (final grade) as the target.
3. `OneHotEncoder` converts text categories into numeric columns.
4. A `RandomForestRegressor` learns patterns from the training split.
5. The script reports MAE and R² on a held-out test split and saves the pipeline.
6. `app.py` loads the saved pipeline and collects inputs through a web form.

## Project structure
```text
AI_Student_Performance_Predictor/
├── dataset/       # downloaded dataset is stored here
├── model/         # trained model is saved here
├── app.py         # Streamlit interface
├── train.py       # data download, preprocessing, training, evaluation
├── requirements.txt
└── README.md
```

## Dataset and citation
Cortez, P. & Silva, A. (2008). Using data mining to predict secondary school
student performance. UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/320/student+performance

## Before putting this on a resume
Run the project yourself, understand the workflow, check the evaluation output,
and make at least one meaningful improvement. Do not describe it as deployed or
production-ready unless you actually deploy and test it.
