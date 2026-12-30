# Customer Churn Prediction — End-to-End MLOps Platform

An end-to-end machine learning and MLOps portfolio project demonstrating customer churn prediction, model serving, experiment tracking, containerization, automated testing, and CI/CD automation.

**Repository:** [Customer Churn Prediction Platform](https://github.com/Ghayas0772/customer-churn-prediction-platform)

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Project Features](#project-features)
3. [Machine Learning Model](#machine-learning-model)
4. [Application Architecture](#application-architecture)
5. [Technology Stack](#technology-stack)
6. [FastAPI Backend](#fastapi-backend)
7. [Streamlit User Interface](#streamlit-user-interface)
8. [MLflow Experiment Tracking](#mlflow-experiment-tracking)
9. [Docker Containerization](#docker-containerization)
10. [Automated Testing](#automated-testing)
11. [CI/CD with GitHub Actions](#cicd-with-github-actions)
12. [Project Screenshots](#project-screenshots)
13. [Project Structure](#project-structure)
14. [Local Development Setup](#local-development-setup)
15. [MLOps Concepts Demonstrated](#mlops-concepts-demonstrated)
16. [Current Project Status](#current-project-status)
17. [Future Enhancements](#future-enhancements)
18. [Learning and Portfolio Purpose](#learning-and-portfolio-purpose)

---

## Project Overview

Customer churn is an important business problem for organizations that want to understand customer behavior, improve retention, and reduce customer attrition.

This project develops a machine learning solution to predict whether a customer is likely to leave a service. It extends the prediction model into an application-oriented MLOps workflow, covering model development, API-based inference, interactive visualization, experiment tracking, containerization, automated testing, and continuous integration and delivery.

The project demonstrates how a machine learning model can be integrated into a structured application workflow rather than remaining only inside a Jupyter Notebook.

### Key Objectives

- Develop a machine learning model for customer churn prediction.
- Explore and prepare customer data for machine learning.
- Build a reusable prediction pipeline.
- Expose model predictions through a FastAPI application.
- Provide an interactive interface using Streamlit.
- Track model experiments using MLflow.
- Containerize application components using Docker.
- Automate testing and build workflows with GitHub Actions.
- Build and publish Docker images to GitHub Container Registry (GHCR).

---

## Project Features

| Component | Description |
|---|---|
| Machine Learning | Customer churn classification using a Logistic Regression pipeline |
| Data Processing | Data preparation and preprocessing for model development |
| Model Evaluation | Classification metrics and prediction threshold evaluation |
| FastAPI | REST API for model inference |
| Streamlit | Interactive customer churn dashboard and prediction interface |
| MLflow | Experiment tracking and model-related information |
| Docker | Containerized application components |
| Docker Compose | Multi-service application configuration |
| Automated Testing | API testing using pytest |
| GitHub Actions | Automated testing and CI/CD workflows |
| GitHub Container Registry | Publishing API and UI Docker images |

---

## Machine Learning Model

The project uses a classification approach to predict customer churn.

### Model Development Workflow

1. Data loading and inspection.
2. Exploratory data analysis.
3. Data cleaning and preprocessing.
4. Feature preparation.
5. Model development.
6. Model evaluation.
7. Prediction pipeline creation.
8. Saving and reusing the trained model.

### Model Pipeline

The trained Logistic Regression model is saved as a reusable scikit-learn pipeline.

The pipeline keeps preprocessing and prediction steps together, reducing the risk of applying different transformations during training and inference.

### Evaluation Metrics

The recorded project evaluation results include:

| Metric | Result |
|---|---:|
| Accuracy | 80.55% |
| ROC-AUC | 0.8419 |
| Prediction Threshold | 0.30 |

These are project evaluation results, not a guarantee of future prediction performance.

The classification threshold affects the balance between identifying customers likely to churn and avoiding false positive predictions.

**Important:** Model evaluation results depend on the dataset, data split, preprocessing, and evaluation methodology. They should not be interpreted as proof of production performance.

---

## Application Architecture

The project connects the machine learning model to an API and an interactive user interface.

```text
                 Customer Churn Dataset
                           |
                           v
                 Data Preparation & EDA
                           |
                           v
                  Model Training Pipeline
                           |
                           v
                    Logistic Regression
                           |
                           v
                     Saved ML Pipeline
                           |
              +------------+------------+
              |                         |
              v                         v
         FastAPI Backend           MLflow Tracking
              |
              v
        Prediction Endpoint
              |
              v
        Streamlit Frontend
              |
              v
       Customer Churn Results

       Docker / Docker Compose
              |
              v
       Containerized Services

       GitHub Actions
              |
              v
       Automated Tests & Builds
              |
              v
       GitHub Container Registry
```

### Main Application Components

**1. Machine Learning Layer**

Responsible for the trained classification pipeline and customer churn predictions.

**2. FastAPI Backend**

Provides an API interface for submitting customer information and obtaining model predictions.

**3. Streamlit Frontend**

Provides an interactive interface for exploring the application, submitting prediction inputs, and viewing model information.

**4. MLflow Experiment Tracking**

Supports experiment tracking and inspection of model-related information.

**5. Docker and Docker Compose**

Provide containerization and application service configuration.

**6. GitHub Actions and GHCR**

Automate testing, image builds, and publishing container images to GitHub Container Registry.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Development | Logistic Regression |
| Model Evaluation | Classification metrics, ROC-AUC |
| Backend | FastAPI |
| Frontend | Streamlit |
| API Server | Uvicorn |
| Experiment Tracking | MLflow |
| Testing | Pytest |
| Containerization | Docker |
| Container Orchestration | Docker Compose |
| CI/CD | GitHub Actions |
| Container Registry | GitHub Container Registry (GHCR) |
| Version Control | Git and GitHub |

---

## FastAPI Backend

The backend exposes the machine learning functionality through a REST API.

Its purpose is to separate the prediction logic from the user interface and make the model accessible through an application interface.

### Backend Capabilities

- Accept customer information for prediction.
- Apply the saved machine learning pipeline.
- Generate churn predictions.
- Return prediction results through an API response.
- Provide interactive API documentation through FastAPI.

FastAPI automatically provides interactive API documentation when the application is running.

---

## Streamlit User Interface

The Streamlit application provides a user-friendly interface for interacting with the churn prediction platform.

### Interface Capabilities

- Customer churn dashboard.
- Customer prediction interface.
- Model information display.
- Interactive application experience.

### Run Streamlit Locally

From the project root directory:

```bash
python -m streamlit run ui/app.py
```

On Windows Command Prompt, you can also use:

```cmd
python -m streamlit run ui\app.py
```

Open the application at:

http://localhost:8501

---

## MLflow Experiment Tracking

MLflow is used to support experiment tracking and model-related information.

Experiment tracking is an important part of an MLOps workflow because it helps organize model development and compare experiments.

### MLflow in This Project

- Experiment tracking.
- Model-related information.
- Experiment inspection through the MLflow interface.

The project includes MLflow tracking code and a local MLflow tracking database.

Local tracking artifacts and the database are not intended to be committed as source-code files.

---

## Docker Containerization

Docker is used to package the application components into containers.

Containerization helps provide a consistent application environment across different systems.

### Docker Components

- API Dockerfile.
- Streamlit UI Dockerfile.
- Docker Compose configuration.
- GHCR-based Docker Compose configuration.

### Build and Run Locally

From the project root:

```bash
docker compose up --build
```

To stop the services:

```bash
docker compose down
```

The project also includes a separate Docker Compose configuration for using published GHCR images:

`docker-compose.ghcr.yml`

---

## Automated Testing

Automated testing helps verify application behavior and identify issues before changes are integrated into the project.

The project includes API tests using pytest.

### Run Tests

From the project root:

```bash
pytest
```

The API test suite has included five automated tests in the successful CI workflow.

Testing is an important part of the MLOps workflow because changes to application code should be checked before building and publishing updated application images.

---

## CI/CD with GitHub Actions

GitHub Actions automates important parts of the project delivery workflow.

### CI/CD Workflow Capabilities

- Automated testing.
- UI checks.
- API Docker image building.
- Streamlit UI Docker image building.
- Publishing container images to GitHub Container Registry.
- Docker Compose configuration using published images.

### CI/CD Workflow

```text
        Code Changes
             |
             v
       GitHub Repository
             |
             v
       GitHub Actions
             |
             v
       Automated Checks
             |
             v
       Build Docker Images
             |
             v
       Publish Images to GHCR
             |
             v
       Container Registry
```

### Verified CI/CD Results

The project has successfully completed CI/CD workflow runs covering:

- Automated CI checks.
- API image publishing.
- API and UI image builds.
- GHCR-based Docker Compose configuration.

The API and UI container images have been published to GitHub Container Registry.

### Published Docker Images

**API Image**

```bash
ghcr.io/ghayas0772/customer-churn-api:latest
```

**Streamlit UI Image**

```bash
ghcr.io/ghayas0772/customer-churn-ui:latest
```

The workflows also publish commit-specific image tags.

### Pull Images from GHCR

API:

```bash
docker pull ghcr.io/ghayas0772/customer-churn-api:latest
```

UI:

```bash
docker pull ghcr.io/ghayas0772/customer-churn-ui:latest
```

**Deployment status:** CI/CD builds and GHCR publishing have been verified. A live cloud deployment has not yet been established as part of this project.

---

## Project Screenshots

The following screenshots demonstrate the application, API, Docker environment, experiment tracking, user interface, and CI/CD workflow.

### 1. FastAPI Interactive Documentation

![FastAPI interactive API documentation](screenshots/01_api_documentation.png)

### 2. Customer Churn Prediction API Response

![Customer churn prediction API response](screenshots/02_prediction_response.png)

### 3. Docker Container

![Docker container running the application](screenshots/03_docker_container.png)

### 4. Automated API Tests

![Automated API tests](screenshots/04_automated_tests.png)

### 5. Customer Churn Prediction — Project View

![Customer churn prediction project screenshot](screenshots/05.png)

### 6. Customer Churn Prediction Results

![Customer churn prediction results](screenshots/05_customer_churn_prediction.png)

### 7. MLflow Experiment Tracking

![MLflow experiment tracking](screenshots/06_mlflow_experiment_tracking.png)

### 8. Streamlit Customer Churn Dashboard

![Streamlit customer churn dashboard](screenshots/07_streamlit_dashboard.png.png)

### 9. Streamlit Prediction Interface

![Streamlit customer churn prediction interface](screenshots/08_streamlit_prediction.png.png)

### 10. Streamlit Model Information

![Streamlit model information](screenshots/09_streamlit_model_information.png.png)

### 11. GitHub Actions Workflow History

![GitHub Actions workflow history](screenshots/10_github_actions_workflow_history.png)

### 12. GitHub Actions Build and Test Details

![GitHub Actions build and test details](<screenshots/11- GitHub Actions Build and Test Details.png>)

---

## Project Structure

The following is the top-level project structure:

```text
customer-churn-mlops/
│
├── .github/
│   └── workflows/
│
├── api/
│
├── data/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── screenshots/
│
├── src/
│
├── tests/
│
├── ui/
│
├── .dockerignore
├── .gitignore
│
├── Dockerfile
├── Dockerfile.ui
│
├── docker-compose.yml
├── docker-compose.ghcr.yml
│
├── requirements.txt
├── requirements-docker.txt
├── requirements-test.txt
├── requirements-ui.txt
│
└── README.md
```

---

## Local Development Setup

### Prerequisites

Install the following tools:

- Python 3.12 or a compatible Python version.
- Git.
- Docker Desktop.
- A code editor such as Visual Studio Code.

### 1. Clone the Repository

```bash
git clone https://github.com/Ghayas0772/customer-churn-prediction-platform.git
```

### 2. Navigate to the Project

```bash
cd customer-churn-prediction-platform
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows Command Prompt:

```cmd
.venv\Scripts\activate
```

### 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Run the Streamlit Interface

```bash
python -m streamlit run ui\app.py
```

Open:

http://localhost:8501

For API and Docker execution, use the project's corresponding application and Docker configuration.

---

## MLOps Concepts Demonstrated

This project brings together several important concepts used in practical machine learning application development.

| MLOps Area | Implementation |
|---|---|
| Model Development | Scikit-learn classification pipeline |
| Model Evaluation | Accuracy and ROC-AUC |
| Reusable Inference | Saved preprocessing and prediction pipeline |
| Model Serving | FastAPI |
| User Interface | Streamlit |
| Experiment Tracking | MLflow |
| Application Packaging | Docker |
| Multi-Service Configuration | Docker Compose |
| Automated Testing | Pytest |
| Continuous Integration | GitHub Actions |
| Container Publishing | GitHub Container Registry |

---

## Current Project Status

The project has implemented and demonstrated the following capabilities:

- Customer churn classification model.
- Reusable machine learning pipeline.
- Model evaluation.
- FastAPI backend.
- Streamlit interface.
- MLflow experiment tracking components.
- Docker containerization.
- Docker Compose configuration.
- Automated API testing.
- GitHub Actions CI/CD workflows.
- API Docker image publishing to GHCR.
- Streamlit UI Docker image publishing to GHCR.
- GHCR-based Docker Compose configuration.
- Project screenshots and documentation.

---

## Future Enhancements

Potential next steps include:

- Cloud deployment of the containerized application.
- Production-oriented model monitoring.
- Automated model retraining.
- Model performance and data drift monitoring.
- Enhanced model lifecycle management.
- Further improvements to deployment automation.

These are future enhancements and should not be confused with features already deployed.

---

## Learning and Portfolio Purpose

This is an end-to-end machine learning engineering and MLOps project that I built 100% independently from start to finish.

It demonstrates the progression from developing a machine learning model to integrating it into a production-ready application with an API, user interface, experiment tracking, containerization, testing, and automated image publishing.

The goal is to apply and showcase the complete machine learning application lifecycle, including the engineering practices required to organize, test, package, and deploy ML applications.

---

## Author

**Ghayasudin Ghayas**

Data Science | Machine Learning | MLOps | AI Engineering

- GitHub: [Ghayas0772](https://github.com/Ghayas0772)
- Project Repository: [Customer Churn Prediction Platform](https://github.com/Ghayas0772/customer-churn-prediction-platform)

---

This is an evolving portfolio project. Features and implementation details may be extended as development continues.
