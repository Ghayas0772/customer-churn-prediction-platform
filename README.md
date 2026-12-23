# Customer Churn Prediction Platform

**An End-to-End Machine Learning & MLOps Project**

A practical Machine Learning engineering project that transforms a customer churn prediction model into a REST API, packages the application with Docker, and introduces automated testing and version control.

<p align="center">
  <img src="screenshots/01_api_documentation.png" alt="Customer Churn Prediction API documentation" width="85%">
</p>

## 1. Project Overview

Customer churn occurs when customers discontinue their relationship with a company. Predicting which customers are more likely to leave can help businesses develop targeted retention strategies and improve customer retention.

This project uses the Telco Customer Churn dataset to demonstrate how a trained machine learning model can be integrated into an application and prepared for deployment.

The project currently includes:

- A serialized Scikit-learn Logistic Regression prediction pipeline.
- A customer churn prediction function.
- A REST API developed with FastAPI.
- Input validation using Pydantic.
- Docker containerization.
- Automated API testing using Pytest.
- Git version control and GitHub integration.

**Project status:** Core API, Docker, automated testing, and initial GitHub integration are implemented. CI/CD, cloud deployment, and production monitoring are planned.

## 2. System Architecture

The following diagram illustrates the current prediction workflow.

```text
                 Customer Information
                          |
                          v
                  FastAPI REST API
                          |
                          v
                 Pydantic Validation
                          |
                          v
                Customer DataFrame
                          |
                          v
               Prediction Function
                          |
                          v
              Scikit-learn Pipeline
                          |
                          v
                 Churn Probability
                          |
                          v
                Classification Rule
                          |
                          v
                 JSON API Response
                          |
                          v
                  Docker Container
```

## 3. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Machine Learning | Scikit-learn, Logistic Regression |
| Data Processing | Pandas, NumPy |
| API Development | FastAPI, Pydantic |
| Model Serialization | Joblib |
| Containerization | Docker |
| Automated Testing | Pytest, FastAPI TestClient |
| Version Control | Git, GitHub |
| Development | VS Code, Jupyter Notebook |

## 4. Model and Prediction Logic

**Model:** Logistic Regression

**Dataset:** Telco Customer Churn

**Original dataset:** 7,043 customer records

**Saved test dataset:** 1,409 records

**Classification threshold:** 0.30 (provisional)

The model produces a probability estimate for the positive class (customer churn). The configured threshold converts that probability into a binary prediction.

### Prediction implementation

The following is the core prediction logic implemented in `src/predict.py`:

```python
def predict_customer_churn(customer_data):
    probability = model.predict_proba(customer_data)[0, 1]

    threshold = model_config["classification_threshold"]
    prediction = int(probability >= threshold)

    return {
        "churn_probability": round(float(probability), 4),
        "classification_threshold": threshold,
        "prediction": prediction,
        "prediction_label": "Churn" if prediction == 1 else "No Churn"
    }
```

The model and its configuration are loaded from the `models/` directory.

**Important evaluation note:** The current evaluation results are exploratory. The test dataset was also used during model comparison and threshold selection, so these results should not be presented as an unbiased final estimate of generalization performance.

## 5. API Implementation

The prediction service is developed using FastAPI.

### Available endpoints

| HTTP Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API health check |
| POST | `/predict` | Generate customer churn prediction |
| GET | `/docs` | Interactive Swagger documentation |

### Prediction endpoint

The API validates customer information, converts it into a DataFrame, and passes it to the prediction function.

```python
@app.post("/predict")
def predict(customer: CustomerData):
    customer_dict = customer.model_dump()

    customer_df = pd.DataFrame([customer_dict])

    result = predict_customer_churn(customer_df)

    return result
```

### Example prediction response

```json
{
  "churn_probability": 0.8582,
  "classification_threshold": 0.3,
  "prediction": 1,
  "prediction_label": "Churn"
}
```

This example represents an estimated churn probability of 85.82%. It is a model estimate, not a guarantee that the customer will churn.

### API documentation

Interactive API documentation is available through Swagger UI:

`http://localhost:8000/docs`

<p align="center">
  <img src="screenshots/01_api_documentation.png" alt="FastAPI Swagger documentation" width="85%">
</p>

### Prediction response screenshot

### Prediction response screenshot

<p align="center">
  <img src="screenshots/02_prediction_response.png" alt="Customer churn prediction response" width="85%">
</p>

### Customer Churn Prediction Example

The following screenshot provides an additional visual example of the customer churn prediction output.

<p align="center">
  <img src="screenshots/05_customer_churn_prediction.png" alt="Customer churn prediction example" width="85%">
</p>

## 6. Docker Containerization

The application is packaged into a Docker image to provide a consistent runtime environment.

### Build the Docker image

```bash
docker build -t customer-churn-api:1.0 .
```
```

### Run the container

```bash
docker run -d --name customer-churn-container -p 8000:8000 customer-churn-api:1.0
```

### Verify the running container

```bash
docker ps
```

### Access the API

`http://localhost:8000/docs`

### Stop the container

```bash
docker stop customer-churn-container
```

### Docker container evidence

<p align="center">
  <img src="screenshots/03_docker_container.png" alt="Running customer churn Docker container" width="85%">
</p>

## 7. Automated Testing

Automated API tests are implemented using Pytest and FastAPI TestClient.

### Run the tests

```bash
python -m pytest tests/test_api.py -v
```

### Current test coverage

| Test | Purpose |
|---|---|
| `test_home_endpoint` | Verifies API health endpoint |
| `test_predict_endpoint` | Verifies prediction endpoint |
| `test_prediction_probability` | Checks probability range |
| `test_prediction_threshold` | Checks classification logic |
| `test_missing_customer_field` | Verifies input validation |

**Latest verified result: 5 tests passed.**

### Test execution evidence

<p align="center">
  <img src="screenshots/04_automated_tests.png" alt="Pytest automated test results" width="85%">
</p>

## 8. Repository Structure

```text
customer-churn-prediction-platform/
│
├── api/
│   └── __init__.py
│
├── models/
│   ├── logistic_regression_churn.joblib
│   └── model_config.json
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 03_model_serialization_and_mlop.ipynb
│
├── src/
│   ├── predict.py
│   ├── evaluate_model.py
│   ├── evaluate_saved_model.py
│   └── prepare_test_data.py
│
├── tests/
│   └── test_api.py
│
├── screenshots/
│   ├── 01_api_documentation.png
│   ├── 02_prediction_response.png
│   ├── 03_docker_container.png
│   └── 04_automated_tests.png
│
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
├── requirements-docker.txt
├── requirements-test.txt
└── README.md
```

## 9. Run the Project Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/Ghayas0772/customer-churn-prediction-platform.git

cd customer-churn-prediction-platform
```

### Step 2: Create a virtual environment

Windows:

```cmd
python -m venv .venv

.venv\Scripts\activate
```

### Step 3: Install application dependencies

```cmd
pip install -r requirements-docker.txt
```

### Step 4: Start the API

```cmd
uvicorn api:app --reload
```

### Step 5: Open Swagger documentation

`http://127.0.0.1:8000/docs`

### Step 6: Run automated tests

Install testing dependencies:

```cmd
pip install -r requirements-test.txt
```

Execute tests:

```cmd
python -m pytest tests/test_api.py -v
```

## 10. MLOps Implementation Roadmap

The project is being developed incrementally, with each capability implemented and verified before moving to the next stage.

### Implemented

- [x] Machine learning prediction pipeline.
- [x] Model serialization using Joblib.
- [x] Prediction configuration management.
- [x] FastAPI REST API.
- [x] Input validation using Pydantic.
- [x] Docker image creation.
- [x] Docker container execution.
- [x] Automated API tests.
- [x] Git version control.
- [x] GitHub repository and initial push.

### Planned

- [ ] GitHub Actions CI/CD automation.
- [ ] Automated testing and Docker image build workflow.
- [ ] Cloud deployment.
- [ ] Model and data versioning.
- [ ] Prediction logging.
- [ ] Data drift monitoring.
- [ ] Model performance monitoring.
- [ ] Model lifecycle management.
- [ ] Deployment rollback strategy.

## 11. Current Limitations and Future Improvements

- The classification threshold is provisional.
- Model evaluation requires an independent validation strategy for an unbiased final performance estimate.
- The API is currently demonstrated locally and through Docker; production cloud deployment is not yet implemented.
- API authentication, rate limiting, structured logging, and production monitoring remain future improvements.

## 12. Project Repository

**GitHub:** https://github.com/Ghayas0772/customer-churn-prediction-platform

**Project focus:** Machine Learning Engineering, REST API development, Docker, automated testing, version control, and progressive implementation of MLOps practices.