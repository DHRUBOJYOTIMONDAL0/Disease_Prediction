Sure. Here is a **clean and concise `README.md`** for your Disease Prediction project. It focuses only on the important project information and **includes the complete setup/run steps**.

````markdown
# Disease Prediction System

A machine learning based web application that predicts a possible disease based on symptoms provided by the user.

The user can describe their symptoms in their own words, for example:

> My body is hot, I have headache and chills.

The system detects the relevant symptoms and uses the selected machine learning model to generate a prediction.

> **Disclaimer:** This project is developed for educational purposes only. It is not a medical diagnosis system.

---

## Features

- Describe symptoms in natural language
- Automatic symptom detection
- Multiple machine learning models
- Disease prediction
- Prediction confidence
- REST API backend
- Simple web-based frontend
- Frontend and backend can be started with one command

### Machine Learning Models

- Logistic Regression
- Random Forest
- SVM
- ANN
- DNN

---

## Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- TensorFlow / Keras
- Jupyter Notebook

### Backend

- Node.js
- Express.js
- CORS

### Frontend

- HTML
- CSS
- JavaScript

---

## Project Structure

```text
Disease-Prediction/
│
├── .venv/
│
├── backend/
│   ├── routes/
│   │   └── prediction.js
│   ├── package.json
│   └── server.js
│
├── dataset/
│   ├── raw/
│   └── processed/
│       └── final_training.csv
│
├── frontend/
│   ├── css/
│   │   └── style.css
│   ├── js/
│   │   └── app.js
│   └── index.html
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── svm.pkl
│   ├── ann.keras
│   ├── dnn.keras
│   └── label_encoder.pkl
│
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_data_cleaning.ipynb
│   └── 03_model_training.ipynb
│
├── python/
│
├── .gitignore
├── package.json
├── requirements.txt
└── README.md
````

                DATASET
                   │
                   ▼
          Dataset Analysis
                   │
                   ▼
           Data Cleaning
                   │
                   ▼
        Feature Preparation
                   │
                   ▼
          Model Training
                   │
          ┌────────┼────────┐
          ▼        ▼        ▼
        Model    Model    Model
          │        │        │
          └────────┼────────┘
                   ▼
             Model Saving
                   │
                   ▼
          Backend Integration
                   │
                   ▼
              Frontend
                   │
                   ▼
          User enters problem
                   │
                   ▼
          Symptom Detection
                   │
                   ▼
          Feature Vector
                   │
                   ▼
         Selected ML Model
                   │
                   ▼
           Disease Result

---


                    ┌─────────────────────┐
                    │        USER         │
                    │                     │
                    │ Describe Symptoms   │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │      FRONTEND       │
                    │                     │
                    │ HTML                │
                    │ CSS                 │
                    │ JavaScript          │
                    └──────────┬──────────┘
                               │
                               │ HTTP Request
                               ▼
                    ┌─────────────────────┐
                    │       BACKEND       │
                    │                     │
                    │ Node.js             │
                    │ Express.js          │
                    │ CORS                │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ SYMPTOM PROCESSING  │
                    │                     │
                    │ User Text           │
                    │       ↓             │
                    │ Symptom Detection   │
                    │       ↓             │
                    │ Feature Vector      │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │ MACHINE LEARNING    │
                    │       MODELS        │
                    │                     │
                    │ Logistic Regression │
                    │ Random Forest       │
                    │ SVM                 │
                    │ ANN                 │
                    │ DNN                 │
                    └──────────┬──────────┘
                               │
                               ▼
                    ┌─────────────────────┐
                    │  PREDICTION RESULT  │
                    │                     │
                    │ Disease             │
                    │ Confidence          │
                    │ Model Used          │
                    └─────────────────────┘

# Project Setup

## 1. Clone or Open the Project

Open Terminal and go to the project folder:

```bash
cd ~/Desktop/Disease-Prediction
```

Check the current location:

```bash
pwd
```

---

## 2. Create Python Virtual Environment

If `.venv` does not already exist:

```bash
python3 -m venv .venv
```

---

## 3. Activate Virtual Environment

```bash
source .venv/bin/activate
```

After activation, the terminal should show:

```text
(.venv)
```

Example:

```text
(.venv) user@MacBook-Air Disease-Prediction %
```

> **Important:** Do not enter the `.venv` folder using `cd .venv`. Keep the terminal in the `Disease-Prediction` project root.

---

## 4. Install Python Dependencies

With `.venv` activated:

```bash
pip install -r requirements.txt
```

Or:

```bash
python3 -m pip install -r requirements.txt
```

---

## 5. Install Root Dependencies

From the project root:

```bash
npm install
```

This installs `concurrently`, which is used to start the frontend and backend together.

---

## 6. Install Backend Dependencies

Go to the backend:

```bash
cd backend
```

Install dependencies:

```bash
npm install
```

Return to the project root:

```bash
cd ..
```

---

# Run the Project

Make sure you are in:

```text
Disease-Prediction/
```

and the Python environment is activated:

```text
(.venv)
```

Run:

```bash
npm start
```

This starts both:

```text
Backend  → http://localhost:5001
Frontend → http://localhost:5500
```

Open the application in your browser:

```text
http://localhost:5500
```

---

# Backend API

## Health Check

```http
GET http://localhost:5001/
```

Test:

```bash
curl http://localhost:5001
```

---

## Get Symptoms

```http
GET http://localhost:5001/api/symptoms
```

Test:

```bash
curl http://localhost:5001/api/symptoms
```

---

## Disease Prediction

```http
POST http://localhost:5001/api/predict
```

Example:

```bash
curl -X POST http://localhost:5001/api/predict \
-H "Content-Type: application/json" \
-d '{
  "model": "logistic_regression",
  "symptoms": {
    "itching": 1,
    "skin_rash": 1
  }
}'
```

---

# How It Works

```text
User describes symptoms
          ↓
Symptom detection
          ↓
Detected symptoms
          ↓
Feature vector
          ↓
Selected ML model
          ↓
Disease prediction
          ↓
Confidence result
```

Example:

```text
Input:
My lower back hurts.

Detected:
Back Pain

Prediction:
Possible disease based on the trained model
```

---

# Development

### Start Backend Only

```bash
npm run backend
```

### Start Frontend Only

```bash
npm run frontend
```

### Start Both

```bash
npm start
```

---

# Stop the Project

Press:

```text
Ctrl + C
```

in the terminal running the project.

---

# Important

The `.venv` directory is only the Python virtual environment.

Always run commands from the project root:

```text
Disease-Prediction/
```

Typical startup:

```bash
cd ~/Desktop/Disease-Prediction
source .venv/bin/activate
npm start
```

Then open:

```text
http://localhost:5500
```

---

## Disclaimer

This project is intended for educational and academic purposes only.

The prediction should not be considered a medical diagnosis or a replacement for professional medical advice.

```
```
