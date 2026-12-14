# Disease Prediction System

An educational machine-learning web application that predicts a possible disease from a set of symptoms. Users can describe symptoms in natural language, choose one of five trained models, and view a prediction with a model confidence score. ANN and DNN predictions also include SHAP-based symptom contribution explanations.

This project is for educational and experimental use only. It is not a medical diagnosis system.

## Features

- Natural-language symptom matching in the browser.
- Logistic Regression, Random Forest, SVM, ANN, and DNN prediction models.
- Disease prediction and model confidence display.
- Node.js/Express API connected to the Python prediction engine.
- SHAP explanations for ANN and DNN predictions.
- Frontend disclaimer and API validation.

## Architecture

```text
User → Frontend (HTML/CSS/JavaScript)
     → Node.js/Express API :5001
     → Python prediction engine
     → Selected trained model
     → Disease + confidence
     → ANN/DNN: SHAP symptom contributions
```

## Technology stack

- Python, Pandas, NumPy, scikit-learn, TensorFlow/Keras, SHAP, Matplotlib, joblib
- Node.js, Express, CORS, concurrently
- HTML, CSS, JavaScript
- Jupyter notebooks for dataset analysis, cleaning, and model evaluation

## Project structure

```text
Disease_Prediction/
├── backend/                 # Active Node/Express API
├── dataset/
│   ├── raw/                 # Training.csv and Testing.csv
│   └── processed/           # Cleaned and final feature tables
├── frontend/                # Browser application
├── models/                  # Trained models, encoders, and metrics
├── notebooks/               # Analysis, cleaning, and training notebooks
├── outputs/xai/             # ANN and DNN SHAP plots
├── python/
│   ├── explainability/      # SHAP implementation and test script
│   ├── prediction/          # Prediction engine and API adapter
│   ├── preprocessing/       # Cleaning and feature preparation
│   ├── training/            # ML/DL training scripts
│   └── utils/               # Evaluation and artifact utilities
├── requirements.txt
├── package.json
├── README.md
└── UPGRADE.md
```

## Installation and startup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm install
npm start
```

The frontend is served on `http://localhost:5500` and the prediction API on `http://localhost:5001`.

For the complete project report, verified evaluation results, SHAP examples, maintenance notes, and change log, see [UPGRADE.md](UPGRADE.md).
