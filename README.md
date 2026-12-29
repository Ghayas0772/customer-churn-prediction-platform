# Customer Churn Prediction Platform

**An End-to-End Machine Learning, MLOps, and CI/CD Portfolio Project**

An end-to-end portfolio project demonstrating how a customer churn model
can be prepared for application use, exposed through a REST API,
presented through a Streamlit interface, tracked with MLflow,
containerized with Docker, tested automatically, and built and published
through GitHub Actions.

**Repository:**
[Ghayas0772/customer-churn-prediction-platform](https://github.com/Ghayas0772/customer-churn-prediction-platform)

------------------------------------------------------------------------

## 1. Project Overview

Customer churn occurs when customers discontinue their relationship with
a company. Predicting which customers may be more likely to leave can
help organizations investigate retention risks and develop targeted
retention strategies.

This project uses the **Telco Customer Churn** dataset to demonstrate an
end-to-end machine learning engineering workflow. It combines a trained
Scikit-learn model with an API, a user interface, experiment tracking,
containerization, automated testing, and CI/CD image publishing.

### Current capabilities

-   Logistic Regression churn prediction pipeline serialized with
    Joblib.
-   Configurable classification threshold.
-   FastAPI REST API with Pydantic input validation.
-   Streamlit user interface for interacting with the prediction
    application.
-   MLflow experiment tracking.
-   Docker images for the API and Streamlit UI.
-   Docker Compose configuration for local application orchestration and
    GHCR-hosted images.
-   Automated API tests using Pytest and FastAPI TestClient.
-   GitHub Actions workflow for automated checks and container image
    builds.
-   Automated publishing of API and UI images to GitHub Container
    Registry (GHCR).

**Project status:** The application, local container workflow,
experiment tracking, automated tests, and GitHub Actions
image-build/publishing workflow have been implemented. Cloud deployment
and production operations are still in progress or planned; this
repository should not be interpreted as evidence of a live production
cloud deployment.

## 2. High-Level Architecture

The project has two application interfaces that use the same churn
prediction capability.

``` text
                       Customer Information
                                |
                  +-------------+-------------+
                  |                           |
                  v                           v
             Streamlit UI                FastAPI REST API
                  |                           |
                  |                     Pydantic validation
                  |                           |
                  +-------------+-------------+
                                |
                                v
                       Prediction function
                                |
                                v
                    Scikit-learn Pipeline
                                |
                                v
                      Churn probability
                                |
                                v
                    Configurable threshold
                                |
                                v
                 Prediction result / response

       MLflow: experiment tracking and recorded model runs

       Docker: separate API and UI container images

       GitHub Actions: automated checks, Docker builds,
                       and publishing images to GHCR
```

## 3. Technology Stack

  Category              Technologies
  --------------------- -----------------------------------
  Programming           Python 3.12
  Machine Learning      Scikit-learn, Logistic Regression
  Data Processing       Pandas, NumPy
  API Development       FastAPI, Pydantic
  User Interface        Streamlit
  Model Serialization   Joblib
  Experiment Tracking   MLflow
  Containerization      Docker, Docker Compose
  Automated Testing     Pytest, FastAPI TestClient
  CI/CD                 GitHub Actions
  Container Registry    GitHub Container Registry (GHCR)
  Version Control       Git, GitHub
  Development           VS Code, Jupyter Notebook

## 4. Model and Prediction Logic

  Item                       Details
  -------------------------- -------------------------------------------
  Dataset                    Telco Customer Churn
  Original dataset size      7,043 customer records
  Saved test dataset size    1,409 records
  Model                      Logistic Regression
  Model artifact             `models/logistic_regression_churn.joblib`
  Classification threshold   0.30 (provisional)
  Model serialization        Joblib

The model estimates the probability that a customer belongs to the churn
class. The configured classification threshold converts that probability
into a binary prediction:

-   Probability greater than or equal to the threshold: `Churn` (`1`).
-   Probability below the threshold: `No Churn` (`0`).

The threshold is configurable through the model configuration rather
than being treated as a universal business rule.

### Core prediction logic

The prediction function follows this general pattern:

``` python
probability = model.predict_proba(customer_data)[0, 1]

threshold = model_config["classification_threshold"]
prediction = int(probability >= threshold)

result = {
    "churn_probability": round(float(probability), 4),
    "classification_threshold": threshold,
    "prediction": prediction,
    "prediction_label": "Churn" if prediction == 1 else "No Churn"
}
```

### Evaluation results and interpretation

The project's exploratory model evaluation recorded the following
metrics:

  Metric       Result
  ---------- --------
  Accuracy     0.8055
  ROC-AUC      0.8419

**Important evaluation limitation:** The saved test dataset was also
used during model comparison and threshold selection. Therefore, these
results are exploratory and should not be presented as an unbiased final
estimate of generalization performance. A separate untouched holdout
dataset or an appropriately designed validation strategy is needed for a
stronger final performance estimate.

## 5. FastAPI REST API

The prediction service is exposed through FastAPI. Incoming customer
data is validated with Pydantic, converted into the structure expected
by the prediction function, and passed to the saved Scikit-learn
pipeline.

### API endpoints

  HTTP method   Endpoint     Purpose
  ------------- ------------ ---------------------------------------
  GET           `/`          API root / health response
  POST          `/predict`   Generate a customer churn prediction
  GET           `/docs`      Interactive Swagger API documentation

When running locally, Swagger documentation is available at:

`http://127.0.0.1:8000/docs`

### Example prediction response

``` json
{
  "churn_probability": 0.8582,
  "classification_threshold": 0.3,
  "prediction": 1,
  "prediction_label": "Churn"
}
```

This example represents an estimated churn probability of 85.82%. It is
a model estimate, not a guarantee that the customer will churn.

### API evidence

```{=html}
<p align="center">
```
`<img src="screenshots/01_api_documentation.png" alt="FastAPI Swagger documentation" width="85%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="screenshots/02_prediction_response.png" alt="Customer churn prediction API response" width="85%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="screenshots/05_customer_churn_prediction.png" alt="Customer churn prediction example" width="85%">`{=html}
```{=html}
</p>
```
## 6. Streamlit User Interface

A Streamlit application provides a browser-based interface for using the
churn prediction functionality without manually sending API requests.

The UI includes a dashboard and prediction experience, along with model
information. It is maintained separately from the API application and
has its own Dockerfile and dependency file.

Start the UI locally from the project root:

``` cmd
python -m streamlit run ui\app.py
```

The default local address is:

`http://localhost:8501`

### Streamlit screenshots

```{=html}
<p align="center">
```
`<img src="screenshots/07_streamlit_dashboard.png" alt="Streamlit customer churn dashboard" width="90%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="screenshots/08_streamlit_prediction.png" alt="Streamlit customer churn prediction interface" width="90%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="screenshots/09_streamlit_model_information.png" alt="Streamlit model information view" width="90%">`{=html}
```{=html}
</p>
```
## 7. MLflow Experiment Tracking

MLflow is included in the project to track machine learning experiments
and make model-development runs easier to inspect and compare.

The local project contains an MLflow tracking database (`mlflow.db`) and
an `mlruns/` directory.

Start the local MLflow UI from the project root:

``` cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

If the `mlflow` command is not recognized, use:

``` cmd
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

`http://127.0.0.1:5000`

```{=html}
<p align="center">
```
`<img src="screenshots/06_mlflow_experiment_tracking.png" alt="MLflow experiment tracking interface" width="90%">`{=html}
```{=html}
</p>
```
## 8. Docker Containerization

The project has separate Docker build definitions for the API and
Streamlit UI:

-   `Dockerfile` --- API image.
-   `Dockerfile.ui` --- Streamlit UI image.

### Build the API image

``` cmd
docker build -t customer-churn-api:latest .
```

### Build the UI image

``` cmd
docker build -f Dockerfile.ui -t customer-churn-ui:latest .
```

### Run the API container

``` cmd
docker run -d --name customer-churn-api -p 8000:8000 customer-churn-api:latest
```

### Run the UI container

``` cmd
docker run -d --name customer-churn-ui -p 8501:8501 customer-churn-ui:latest
```

### Verify running containers

``` cmd
docker ps
```

### Stop the containers

``` cmd
docker stop customer-churn-api
docker stop customer-churn-ui
```

The repository also includes `docker-compose.yml` for the local
container setup and `docker-compose.ghcr.yml` for the GHCR image
configuration. Review the relevant Compose file before running it, and
make sure Docker Desktop is running.

### Docker evidence

```{=html}
<p align="center">
```
`<img src="screenshots/03_docker_container.png" alt="Docker container evidence" width="85%">`{=html}
```{=html}
</p>
```
## 9. Automated Testing

The project includes automated API tests using Pytest and FastAPI
TestClient.

Run the tests from the project root:

``` cmd
python -m pytest tests -v
```

The API test suite includes checks for:

  -----------------------------------------------------------------------
  Test                                Purpose
  ----------------------------------- -----------------------------------
  `test_home_endpoint`                Verifies the API root endpoint

  `test_predict_endpoint`             Verifies the prediction endpoint

  `test_prediction_probability`       Checks the returned probability
                                      range

  `test_prediction_threshold`         Checks threshold-based
                                      classification behavior

  `test_missing_customer_field`       Verifies input validation for
                                      missing fields
  -----------------------------------------------------------------------

**Previously verified local result:** 5 tests passed.

```{=html}
<p align="center">
```
`<img src="screenshots/04_automated_tests.png" alt="Pytest automated test results" width="85%">`{=html}
```{=html}
</p>
```
The GitHub Actions workflow also includes automated test/check jobs. A
successful workflow run indicates that the configured jobs completed
successfully for that commit.

## 10. GitHub Actions CI/CD and GHCR Publishing

GitHub Actions automates parts of the project's integration and
container publishing workflow.

The repository's workflow history contains successful runs for the CI
workflow, GHCR publishing, the Streamlit UI and image publishing, and
the GHCR Docker Compose configuration.

### Workflow capabilities verified by the run summaries

-   Automated workflow execution on GitHub.
-   Test and UI-check jobs.
-   Separate Docker build jobs for the API and Streamlit UI.
-   Publishing of both container images to GitHub Container Registry.
-   `latest` and commit-specific image tags.
-   Docker build summaries and downloadable build records.

### Published container images

**API image**

``` text
ghcr.io/ghayas0772/customer-churn-api:latest
```

**Streamlit UI image**

``` text
ghcr.io/ghayas0772/customer-churn-ui:latest
```

The workflow also publishes commit-specific tags, allowing an image to
be associated with the source revision used to build it.

### GitHub Actions evidence

Workflow history and detailed build/test evidence can be added below
after the screenshots have been saved in the repository:

```{=html}
<p align="center">
```
`<img src="screenshots/10_github_actions_workflow_history.png" alt="GitHub Actions workflow history" width="95%">`{=html}
```{=html}
</p>
```
```{=html}
<p align="center">
```
`<img src="screenshots/11_github_actions_build_test_details.png" alt="GitHub Actions Docker build and test job summaries" width="95%">`{=html}
```{=html}
</p>
```
**Build evidence note:** The detailed workflow summary for the December
25, 2026 run reports successful API and UI Docker builds and publication
tags. The API and UI build records reported build durations of 34
seconds and 43 seconds, respectively. GitHub also displayed Node.js 20
deprecation warnings for some workflow actions; these warnings did not
cause that run to fail and should be addressed by updating the affected
actions when compatible versions are available.

**Scope clarification:** Building and publishing images to GHCR is a
CI/CD artifact-publishing step. It does not, by itself, mean the
application has been deployed to a live cloud production environment.

## 11. Repository Structure

The following is a high-level view of the project. Some generated
folders and local runtime files are omitted.

``` text
customer-churn-prediction-platform/
│
├── .github/
│   └── workflows/                 # GitHub Actions workflow definitions
│
├── api/                           # FastAPI application
├── data/                          # Dataset and evaluation data
├── models/
│   ├── logistic_regression_churn.joblib
│   └── model_config.json
│
├── notebooks/                     # Data exploration and model work
├── reports/                       # Evaluation outputs and reports
├── screenshots/                   # Project evidence images
├── src/
│   ├── predict.py
│   ├── evaluate_model.py
│   ├── evaluate_saved_model.py
│   └── prepare_test_data.py
│
├── tests/                          # Automated tests
├── ui/
│   └── app.py                      # Streamlit application
│
├── Dockerfile                      # API image
├── Dockerfile.ui                   # Streamlit UI image
├── docker-compose.yml              # Local Compose configuration
├── docker-compose.ghcr.yml         # GHCR image Compose configuration
├── requirements.txt
├── requirements-docker.txt
├── requirements-test.txt
├── requirements-ui.txt
└── README.md
```

## 12. Run the Project Locally

### Step 1: Clone the repository

``` cmd
git clone https://github.com/Ghayas0772/customer-churn-prediction-platform.git
cd customer-churn-prediction-platform
```

### Step 2: Create and activate a virtual environment

``` cmd
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install dependencies

Install the project dependencies:

``` cmd
pip install -r requirements.txt
```

For the API container dependencies:

``` cmd
pip install -r requirements-docker.txt
```

For testing:

``` cmd
pip install -r requirements-test.txt
```

For the Streamlit UI:

``` cmd
pip install -r requirements-ui.txt
```

### Step 4: Start the API

``` cmd
uvicorn api:app --reload
```

Open the API documentation:

`http://127.0.0.1:8000/docs`

### Step 5: Start the Streamlit UI

Open another terminal, activate the virtual environment, and run:

``` cmd
python -m streamlit run ui\app.py
```

Open:

`http://localhost:8501`

### Step 6: Run automated tests

``` cmd
python -m pytest tests -v
```

### Step 7: Start MLflow

In another terminal:

``` cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open:

`http://127.0.0.1:5000`

## 13. MLOps Implementation Roadmap

The project is developed incrementally. The checklist distinguishes
implemented capabilities from work that remains.

### Implemented

-   [x] Churn prediction pipeline using Scikit-learn.
-   [x] Model serialization with Joblib.
-   [x] Configurable prediction threshold.
-   [x] FastAPI REST API.
-   [x] Pydantic input validation.
-   [x] Streamlit user interface.
-   [x] MLflow experiment tracking setup.
-   [x] API and UI Dockerfiles.
-   [x] Docker Compose configuration files.
-   [x] Automated API tests.
-   [x] GitHub Actions workflow.
-   [x] CI test/check jobs in GitHub Actions.
-   [x] Automated API and UI Docker builds.
-   [x] Publishing API and UI images to GHCR.
-   [x] Commit-specific container image tags.

### In progress / planned

-   [ ] Complete and verify cloud deployment.
-   [ ] Establish a separate, untouched final evaluation dataset.
-   [ ] Strengthen model and data versioning practices.
-   [ ] Implement durable prediction logging.
-   [ ] Add data drift monitoring.
-   [ ] Add model performance monitoring.
-   [ ] Implement production authentication and rate limiting.
-   [ ] Add structured application logging and operational alerting.
-   [ ] Define and test deployment rollback procedures.
-   [ ] Review and update deprecated GitHub Actions runtime
    dependencies.

## 14. Limitations and Responsible Interpretation

-   The classification threshold of 0.30 is provisional and should be
    selected based on business costs, retention capacity, and validation
    results.
-   The current evaluation dataset was used during model comparison and
    threshold selection. The reported metrics are exploratory, not an
    unbiased final estimate of performance on unseen data.
-   A churn probability is a model estimate, not a certainty about an
    individual customer's future behavior.
-   GHCR image publishing is implemented, but it should not be confused
    with a live production cloud deployment.
-   Production-grade security, monitoring, logging, and operational
    recovery practices remain areas for further development.

## 15. Project Repository

**GitHub:**
<https://github.com/Ghayas0772/customer-churn-prediction-platform>

**Project focus:** Machine Learning Engineering, predictive analytics,
REST API development, Streamlit, experiment tracking, Docker, automated
testing, GitHub Actions, CI/CD, and progressive implementation of MLOps
practices.
