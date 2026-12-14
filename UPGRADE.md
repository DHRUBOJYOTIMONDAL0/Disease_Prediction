# Disease Prediction Project Report

## 1. Project introduction

Disease Prediction is an educational web application that maps a user's reported symptoms to a possible disease using trained machine-learning and deep-learning classifiers. The application includes a browser frontend, a Node.js/Express HTTP API, a Python prediction engine, persisted model artifacts, and SHAP explainability for the two neural-network models.

The application is a technical demonstration. Its output is not a clinical diagnosis, and its confidence values are model output scores rather than medical certainty.

## 2. Problem statement

Disease datasets commonly represent symptoms as binary features and diseases as class labels. The project explores how several classification algorithms can use those features to produce a possible disease prediction, while keeping the interaction simple enough for a web user. The later SHAP integration addresses a second problem: a prediction alone does not show which selected symptoms influenced the ANN or DNN output.

## 3. Objectives

- Prepare symptom and disease data for supervised classification.
- Train and preserve five different classification models.
- Compare models using accuracy, precision, recall, and F1-score.
- Expose predictions through a reusable Python interface and a web API.
- Let users describe symptoms in natural language through the frontend.
- Display prediction confidence and, for ANN/DNN, local symptom contributions.
- Preserve a clear distinction between prediction, explainability, and medical decision-making.

## 4. Original feature set

The pre-SHAP application provided:

- Symptom description through a browser text area.
- Browser-side mapping from common phrases to dataset symptom names.
- Selection among Logistic Regression, Random Forest, SVM, ANN, and DNN.
- Disease prediction from a binary symptom vector.
- A confidence score for the selected model.
- A Node.js/Express backend connected to Python model inference.
- A frontend disclaimer stating that the result is educational and not medical advice.

## 5. Current feature set

The current working tree preserves the original features and adds:

- SHAP explanations for ANN and DNN predictions.
- Ranked contributions for active symptoms returned by the Python API.
- Frontend rendering of SHAP contributions, including positive/negative influence labels.
- Persisted ANN and DNN SHAP waterfall-style output images.
- SHAP explainer caching during the Python process so an explainer is not recreated for every request.
- API validation for model names and symptom payloads.

Traditional ML models continue to return disease and confidence without SHAP explanations.

## 6. Original system architecture

The original documented workflow was a sequential machine-learning pipeline:

```text
Raw dataset
    ↓
Dataset analysis
    ↓
Data cleaning
    ↓
Feature preparation
    ↓
Train five models
    ↓
Save model artifacts
    ↓
Backend integration
    ↓
Frontend prediction result
```

The original runtime interaction was:

```text
User → HTML/CSS/JavaScript frontend
     → Node.js/Express backend
     → Python prediction script
     → Selected ML/DL model
     → Disease and confidence
```

## 7. Updated system architecture

```text
┌──────────────┐
│ User         │
│ symptom text │
└──────┬───────┘
       ▼
┌────────────────────────┐
│ Frontend                │
│ alias matching, vector  │
│ creation, result UI     │
└──────┬─────────────────┘
       │ POST /api/predict
       ▼
┌────────────────────────┐
│ Node.js / Express :5001│
│ validation and process  │
│ management              │
└──────┬─────────────────┘
       │ JSON over stdin
       ▼
┌────────────────────────┐
│ Python prediction layer │
│ feature alignment and   │
│ model inference         │
└──────┬─────────────────┘
       ▼
┌──────────────────────────────────────┐
│ Logistic Regression │ Random Forest  │
│ SVM                 │ ANN │ DNN      │
└──────────┬───────────────────────────┘
           │
           ├── Traditional ML: disease + confidence
           │
           └── ANN/DNN: GradientExplainer → ranked SHAP symptoms
                                      ↓
                              Frontend explanation panel
```

The active runtime uses `backend/server.js` and `backend/routes/prediction.js`. An alternate ES-module implementation remains under `backend/src/`; it is documented as unused maintenance code and is not part of the active startup path.

## 8. Project directory structure

```text
Disease_Prediction/
├── backend/
│   ├── routes/prediction.js             # Active POST /api/predict route
│   ├── server.js                        # Active Express server, port 5001
│   ├── package.json
│   ├── package-lock.json
│   └── src/                             # Alternate unused backend structure
│       ├── config/app.js
│       ├── controllers/predictionController.js
│       ├── middleware/errorHandler.js
│       ├── routes/predictionRoutes.js
│       └── services/predictionService.js
├── dataset/
│   ├── raw/Training.csv
│   ├── raw/Testing.csv
│   └── processed/
│       ├── cleaned_training.csv
│       ├── cleaned_testing.csv
│       └── final_training.csv
├── frontend/
│   ├── index.html
│   ├── result.html
│   ├── css/style.css
│   └── js/app.js
├── models/
│   ├── ann.keras
│   ├── dnn.keras
│   ├── dl_metadata.pkl
│   ├── label_encoder.pkl
│   ├── label_encoder_final.pkl
│   ├── logistic_regression*.pkl
│   ├── random_forest*.pkl
│   ├── svm*.pkl
│   ├── model_comparison.csv
│   └── model_comparison_cv.csv
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_data_cleaning.ipynb
│   └── 03_model_training.ipynb
├── outputs/xai/
│   ├── ann_individual_shap.png
│   └── dnn_individual_shap.png
├── python/
│   ├── explainability/
│   │   ├── shap_explainer.py
│   │   └── test_shap.py
│   ├── prediction/
│   │   ├── predict.py
│   │   ├── predict_api.py
│   │   ├── predict_backup.py
│   │   └── test_*.py
│   ├── preprocessing/
│   │   ├── data_cleaning.py
│   │   └── data_preprocessing.py
│   ├── training/
│   │   ├── train_ml_models.py
│   │   └── train_dl_models.py
│   └── utils/
│       ├── evaluation.py
│       └── model_utils.py
├── package.json
├── requirements.txt
├── README.md
└── UPGRADE.md
```

## 9. Dataset description

The checked-in raw dataset contains:

| File | Rows | Columns | Role |
|---|---:|---:|---|
| `dataset/raw/Training.csv` | 4,920 | 134 | Training data before removal of the extra unnamed column |
| `dataset/raw/Testing.csv` | 42 | 133 | Held-out testing data |

The cleaned datasets contain 132 symptom features plus the `prognosis` target. The notebook records 41 disease classes. Features are binary symptom indicators; the target is a disease/prognosis label.

`final_training.csv` contains 304 rows and 132 symptom columns plus the target, and is used by the later model-artifact workflow and the active backend's symptom-header endpoint.

## 10. Data cleaning and preprocessing

The notebook workflow:

1. Loads `Training.csv` and `Testing.csv`.
2. Removes the extra `Unnamed` column.
3. Checks missing values; the recorded cleaned data has no missing values.
4. Removes duplicate records in the later final-dataset workflow.
5. Separates the `prognosis` target from symptom columns.
6. Converts symptom values to numeric feature matrices.
7. Encodes disease labels with `LabelEncoder`.
8. Preserves feature order in saved model metadata and during prediction.

The shared Python preprocessing helper also normalizes column names and fills non-numeric feature values with zero. The browser performs phrase-to-symptom alias matching, then creates a zero/one dictionary aligned to the feature names returned by `/api/symptoms`.

## 11. Feature engineering

No derived clinical features are implemented. The principal representation is a binary symptom vector. The frontend applies vocabulary/alias matching, for example mapping “skin rash” to `skin_rash`, “itchy” to `itching`, and “nodal skin eruptions” to `nodal_skin_eruptions`.

## 12. Machine-learning and deep-learning models

### Logistic Regression

The training script uses a `StandardScaler` and `LogisticRegression(max_iter=2000)` in a scikit-learn pipeline. The saved final artifact is loaded for inference and provides class probabilities through `predict_proba`.

### Random Forest

The training script uses `RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)`. Its class probability maximum is displayed as the confidence score.

### SVM

The SVM uses a `StandardScaler` and `SVC(probability=True, random_state=42)` in a pipeline. Its probability output is used for the displayed confidence score.

### ANN

The neural-network implementation has an input layer, a dense 128-unit ReLU layer, dropout, and a softmax output layer. It is trained with Adam and sparse categorical cross-entropy. The persisted model is `models/ann.keras`.

### DNN

The DNN extends the ANN structure with additional dense layers of 64 and 32 ReLU units and dropout layers before the softmax output. The persisted model is `models/dnn.keras`.

## 13. Model training methodology

The original notebook trains and evaluates models from the cleaned training/testing tables. The script-based ML path uses an 80/20 split with `random_state=42` and stratification when possible. The script-based DL path uses a 20% validation split, 30 epochs, and batch size 32.

The repository also contains later cross-validation calculations in the notebook. Those results are stored separately in `models/model_comparison_cv.csv` and must not be conflated with the held-out comparison in `models/model_comparison.csv`.

## 14. Evaluation methodology

The primary comparison below is transcribed from `models/model_comparison.csv` and corroborated by the recorded outputs in `notebooks/03_model_training.ipynb`. Metrics are percentage values for the recorded evaluation run.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 100.00% | 100.00% | 100.00% | 100.00% |
| SVM | 100.00% | 100.00% | 100.00% | 100.00% |
| Random Forest | 97.62% | 98.81% | 97.62% | 97.62% |
| ANN | 97.62% | 98.81% | 97.62% | 97.62% |
| DNN | 97.62% | 98.81% | 97.62% | 97.62% |

These values are evaluation results for the recorded dataset and procedure, not evidence of clinical reliability. The testing set contains only 42 records, and the dataset is a structured symptom-label dataset rather than a clinical validation cohort.

### Separate cross-validation artifact

`models/model_comparison_cv.csv` is a separate artifact. Its recorded values are 100.00% for accuracy, precision, recall, and F1-score for all five models. These cross-validation values are not merged into the primary comparison table above and should be interpreted as a different evaluation procedure.

## 15. SHAP integration and purpose

SHAP (SHapley Additive exPlanations) is used to explain an individual ANN or DNN prediction. It identifies the contribution of input features to the selected output class. In this project, the explanation is local: it describes the symptoms for one prediction and is not a global measure of model quality.

SHAP does not automatically improve accuracy, precision, recall, or F1-score. No separate pre-SHAP/post-SHAP predictive evaluation was recorded. Therefore, the documented model metrics remain the recorded values above; the SHAP change adds explainability, not a claimed performance improvement.

## 16. SHAP implementation details

The active implementation is in `python/explainability/shap_explainer.py` and is called by `python/prediction/predict.py`.

- `shap.GradientExplainer` is initialized with the ANN or DNN and a background sample from `cleaned_training.csv`.
- The background uses up to the first 50 rows in the active prediction path.
- Input features are reindexed to the neural-network feature metadata.
- The predicted class is selected from the model's softmax output.
- SHAP output shapes are normalized for supported SHAP return formats.
- Only active input symptoms are returned as contributions.
- Contributions are sorted by absolute SHAP value and the top results are returned to the frontend.
- Existing plot generation uses Matplotlib and saves to `outputs/xai/`.

## 17. Before SHAP versus after SHAP

| Capability | Before SHAP | After SHAP |
|---|---|---|
| Disease prediction | Available | Preserved |
| Five models | Available | Preserved |
| Confidence display | Available | Preserved |
| Frontend/backend integration | Available | Preserved |
| ANN/DNN symptom contributions | Not available | Available through SHAP |
| Frontend explanation panel | Not available | Displays ANN/DNN contributions |
| Traditional ML SHAP explanations | Not available | Still not returned; traditional models predict normally |
| Predictive metrics | Existing recorded values | No SHAP-caused improvement claimed |

## 18. ANN SHAP result

For the verified example using `itching`, `skin_rash`, and `nodal_skin_eruptions`:

- Prediction: **Fungal infection**
- Confidence: **99.97%**
- SHAP explanation: returned successfully
- Positive contributions returned by the live API:

| Symptom | SHAP value | Influence |
|---|---:|---|
| `nodal_skin_eruptions` | 0.2548587024 | Positive |
| `skin_rash` | 0.0903547928 | Positive |
| `itching` | 0.0383647047 | Positive |

![ANN individual SHAP explanation](outputs/xai/ann_individual_shap.png)

The checked-in ANN plot also visualizes the strongest ranked contributions for the plotted example. Plot labels and the live API output can differ when the plotted input record and the API symptom vector are not identical; the numeric table above is specifically the verified live API response.

## 19. DNN SHAP result

For the same verified example:

- Prediction: **Fungal infection**
- Confidence: **100.00%**
- SHAP explanation: returned successfully
- Positive contributions returned by the live API:

| Symptom | SHAP value | Influence |
|---|---:|---|
| `nodal_skin_eruptions` | 0.1171381176 | Positive |
| `skin_rash` | 0.0502517223 | Positive |
| `itching` | 0.0174742229 | Positive |

![DNN individual SHAP explanation](outputs/xai/dnn_individual_shap.png)

The plots are local explanation artifacts, not overall ANN/DNN evaluation charts.

## 20. API integration and testing

The active API accepts a JSON object containing a model name and a symptom dictionary. `backend/routes/prediction.js` validates the model against the five allowed names, starts `python/prediction/predict_api.py`, sends JSON through standard input, and returns the Python JSON result.

The verified live API test used:

- `itching: 1`
- `skin_rash: 1`
- `nodal_skin_eruptions: 1`

| Model | Predicted disease | Confidence |
|---|---|---:|
| Logistic Regression | Fungal infection | 53.07% |
| Random Forest | Fungal infection | 83.50% |
| SVM | Fungal infection | 16.47% |
| ANN | Fungal infection | 99.97% |
| DNN | Fungal infection | 100.00% |

These confidence values are model output scores for one input vector. They are not medical certainty, calibrated clinical risk, or a diagnosis.

## 21. Frontend integration

`frontend/index.html` provides model selection, a symptom text area, an analyze button, detected-symptom display, prediction controls, confidence display, and an explanation panel. `frontend/js/app.js`:

1. Matches phrases against a browser-side alias map.
2. Displays the detected symptom count and labels.
3. Builds a complete zero/one symptom dictionary.
4. Sends the selected model and symptom dictionary to `http://localhost:5001/api/predict`.
5. Displays disease, confidence, and model name.
6. Shows SHAP contribution cards only for ANN and DNN.

The frontend is static HTML/CSS/JavaScript and is served by the root `npm start` script through `python3 -m http.server 5500`.

## 22. Screenshots and visual results

The repository contains two usable explainability images:

- [ANN SHAP plot](outputs/xai/ann_individual_shap.png)
- [DNN SHAP plot](outputs/xai/dnn_individual_shap.png)

No frontend browser screenshot was found in the repository during inspection. A captured frontend screenshot can be added later if required for a presentation or report.

## 23. Installation and execution

### Python environment

The repository contains a working `.venv` using Python 3.11.14. The documented pinned versions are:

- NumPy 2.4.6
- TensorFlow 2.21.0
- SHAP 0.51.0
- Matplotlib 3.11.2

Create or activate an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Start the application

From the project root:

```bash
npm install
npm start
```

The root script starts:

- Backend: `node server.js` from `backend/`, at `http://localhost:5001`
- Frontend: `python3 -m http.server 5500` from `frontend/`, at `http://localhost:5500`

### Direct Python checks

With the project environment active, the repository includes scripts such as:

```bash
python python/prediction/test_all_models.py
python python/prediction/test_prediction.py
python python/explainability/test_shap.py
```

The SHAP test script can regenerate output plots; the checked-in plots documented in this report were inspected without retraining models.

## 24. Dependencies

Python dependencies are listed in `requirements.txt`. They are based on imports in the prediction, preprocessing, training, explainability, evaluation, and notebook code:

| Dependency | Use |
|---|---|
| pandas | Dataset loading and tabular feature preparation |
| NumPy | Numeric arrays and model input conversion |
| scikit-learn | Preprocessing, classifiers, metrics, and label encoding |
| TensorFlow/Keras | ANN and DNN models |
| joblib | Persisted model and metadata artifacts |
| SHAP | ANN/DNN explainability |
| Matplotlib | SHAP plots |
| Jupyter | Running the project notebooks |

The prior `seaborn` and `openpyxl` entries were not required by the inspected current imports and were removed to keep the runtime requirements focused. Node dependencies are managed separately by the project `package.json`/lockfiles; the active backend requires Express and CORS, while `concurrently` runs the two services.

## 25. Testing and verification

The documentation update verified:

- Repository structure and tracked/untracked state.
- Dataset row/column counts and processed files.
- Model comparison values in `models/model_comparison.csv`.
- Separate cross-validation values in `models/model_comparison_cv.csv`.
- The recorded notebook evaluation outputs.
- Five live prediction outputs using the project `.venv`.
- ANN and DNN live SHAP values for the documented symptom vector.
- Existing ANN and DNN image artifacts.
- Python imports and working environment versions.
- Relative README/UPGRADE links and image paths by checking that the referenced files exist.

No models were retrained, no datasets were changed, and no prediction algorithm was modified.

## 26. Limitations

- The application predicts from a limited structured symptom dataset and does not collect clinical history, examination findings, laboratory results, age, medication, or other medical context.
- The held-out test set has only 42 records.
- The recorded metrics do not establish clinical reliability or generalization to real patients.
- Model confidence is not medical certainty and may not be calibrated.
- Browser symptom matching depends on the maintained alias list and may miss phrases outside that vocabulary.
- SHAP explanations describe model behavior for an individual input; they do not establish causation or clinical importance.
- SHAP is currently returned only for ANN and DNN.
- The current Node backend hard-codes the Python interpreter path to `.venv/bin/python`.
- The active backend imports Express and CORS; their lockfile entries exist, but the active `backend/package.json` does not declare them explicitly. This is a packaging maintenance note and was not changed here.
- The alternate `backend/src/` implementation is not wired into the active CommonJS server.
- `python/preprocessing/data_cleaning.py` references `dataset/raw/Final_Augmented_dataset_Diseases_and_Symptoms.csv`, which is not present in the repository. This is documented as a maintenance issue and was not changed as part of the documentation update.

## 27. Future scope

- Add a maintained configuration layer for dataset, model, and Python paths.
- Consolidate the active and alternate backend implementations.
- Add automated API and frontend integration tests.
- Add calibrated confidence analysis and stronger external validation.
- Expand natural-language symptom handling with a tested NLP component.
- Add model versioning and reproducible training metadata.
- Add a frontend screenshot and accessibility review.
- Add global and comparative explainability views while preserving the distinction between explanation and diagnosis.
- Resolve the missing augmented-dataset reference only after confirming the intended source and preserving current artifacts.

## 28. Conclusion

The project demonstrates an end-to-end disease-prediction prototype: data preparation, five trained classifiers, persisted model inference, a browser frontend, a Node/Python API boundary, and local SHAP explanations for the neural networks. The SHAP addition improves transparency for selected ANN and DNN predictions while leaving the predictive models and recorded evaluation results unchanged. The system remains an educational prototype and requires broader validation before any real-world medical use could be considered.

## 29. References

- Project notebooks: `notebooks/01_dataset_analysis.ipynb`, `notebooks/02_data_cleaning.ipynb`, and `notebooks/03_model_training.ipynb`.
- Project evaluation artifact: `models/model_comparison.csv`.
- Project cross-validation artifact: `models/model_comparison_cv.csv`.
- SHAP documentation: <https://shap.readthedocs.io/>.
- scikit-learn documentation: <https://scikit-learn.org/stable/>.
- TensorFlow/Keras documentation: <https://www.tensorflow.org/guide/keras>.

## 30. Project change log

| Date | Change description | Features/files affected | Dependencies | Tests/verification | Breaking changes |
|---|---|---|---|---|---|
| Date not recorded | Original disease-prediction prototype established. | Dataset workflow, five model artifacts, Python prediction code, Node backend, and frontend. | Existing project dependencies; exact historical versions not recorded. | Evaluation outputs and prediction scripts are present in the repository. | None recorded. |
| Date not recorded | SHAP explainability added for ANN and DNN. | `python/explainability/`, `python/prediction/predict.py`, frontend SHAP panel, and `outputs/xai/ann_individual_shap.png` / `dnn_individual_shap.png`. | SHAP and its plotting/runtime dependencies. | Verified ANN/DNN explanations and live API outputs documented above. | Traditional model response behavior preserved; no accuracy change claimed. |
| 2026-12-14 | Documentation and dependency maintenance update. | Rewrote `README.md`, created `UPGRADE.md`, and updated `requirements.txt`. | Added `joblib` and `shap`; pinned the supplied working versions of NumPy, TensorFlow, SHAP, and Matplotlib; removed unreferenced `seaborn` and `openpyxl`. | Checked repository structure, links, image paths, imports, model CSVs, notebook outputs, and live predictions. | None. Application source, datasets, notebooks, models, and outputs were not modified. |

Exact dates for earlier implementation changes were not recorded in the repository, so they are intentionally marked as “Date not recorded” rather than inferred.

## 31. Maintenance notes

- Keep this report synchronized when models, metrics, API contracts, frontend behavior, dependencies, or screenshots change.
- Do not treat SHAP output as a replacement for evaluation metrics.
- Keep `model_comparison.csv` and `model_comparison_cv.csv` documented separately.
- Confirm any future change to the missing augmented-dataset path before modifying preprocessing code.
