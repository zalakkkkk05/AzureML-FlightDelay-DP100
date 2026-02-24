# Flight Delay Prediction — Azure Machine Learning (DP-100)

**End-to-end cloud ML: Compute Cluster Provisioning, Experiment Tracking, Hyperparameter Sweeps, Pipeline Orchestration, and Designer — all on Microsoft Azure**

![Azure](https://img.shields.io/badge/Microsoft_Azure-ML_Studio-blue?logo=microsoftazure)
![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python)
![Status](https://img.shields.io/badge/Experiments-Completed-brightgreen)
![R2](https://img.shields.io/badge/Best_R²-0.8073-orange)

---

## Project Overview

This project was built as part of the **Microsoft DP-100: Designing and Implementing a Data Science Solution on Azure** certification. It covers the full enterprise ML lifecycle on Azure — from infrastructure provisioning through experiment tracking, hyperparameter tuning, pipeline orchestration, and a visual no-code pipeline in Azure ML Designer.

**Dataset:** `flightdelaydata` — predicting arrival delay (`ArrDelay`) from flight scheduling features registered in Azure Blob Storage.

---

## What Was Built — 4 Distinct Workflows

### 1. Compute Cluster Provisioning (`cluster_creation.ipynb`)

Programmatically provisioned a scalable Azure ML compute cluster from scratch using the Python SDK:

- VM type: `STANDARD_DS3_V2` (4 cores, 14GB RAM)
- Auto-scaling: 0–4 nodes (scales to zero when idle — cost optimised)
- Idle timeout: 300 seconds before scale-down
- Verified cluster health and provisioning state via SDK

```python
compute_config = AmlCompute.provisioning_configuration(
    vm_size='STANDARD_DS3_V2',
    max_nodes=4,
    min_nodes=0,
    idle_seconds_before_scaledown=300
)
```

### 2. Data Loading, Feature Engineering & Dataset Registration (`loadandtransform.ipynb`)

Connected to registered Azure dataset, applied transformations, and registered a new filtered dataset back to Azure Blob Storage:

- Loaded `flightdelaydata` as a Pandas DataFrame via Azure SDK
- Filtered for Delta carrier (`Carrier == 'DL'`) with `DepDelay < 20`
- Engineered a new feature: `DepDelaySquare = DepDelay²`
- Registered transformed dataset (`flightdelayflitered`) to Azure Blob as a versioned Tabular Dataset

### 3. Hyperparameter Sweep — Ridge Regression with Parallel Runs (`executor.ipynb` + `training.py`)

The core ML experiment: submitted 7 parallel training jobs on the cloud compute cluster, each with a different Ridge regularisation (L2) rate, and tracked all metrics in Azure ML Experiments.

**Training script (`training.py`):**
- Features used: `DayofMonth`, `DayOfWeek`, `Month`, `OriginAirportID`, `DepDelay`
- Model: Ridge Regression with parameterised `alpha` (L2 rate)
- Metrics logged to Azure ML Run: `L2_Rate`, `r_squared`, `mean_squared_error`
- Model saved as `outputs/model.pkl` per run

**Experiment runs — actual results:**

| L2 Rate | R² Score | MSE | Status |
|---|---|---|---|
| 0.0 | 0.8073 | 164.07 | Completed |
| 0.2 | 0.8073 | 164.07 | Completed |
| 0.5 | 0.8073 | 164.07 | Completed |
| 1.0 | 0.8073 | 164.07 | Completed |
| 5.0 | 0.8073 | 164.07 | Completed |
| 10.0 | 0.8073 | 164.07 | Completed |
| 20.0 | 0.8073 | 164.07 | Completed |

All 7 runs submitted and completed on the `shortinstance` cluster. Results show regularisation had minimal impact on this dataset at this feature set, indicating the linear relationship is well-captured without overfitting.

### 4. Pipeline Orchestration (`pipelinerun.py` / `pipelinerun.ipynb`)

Constructed a reusable, multi-step Azure ML Pipeline that chains data preparation and model training:

- **Step 1:** `prepare_data.py` — data cleaning and output saved to `PipelineData` intermediate storage
- **Step 2:** 7 parallel `train_model.py` steps, one per L2 rate, each consuming the prepared data
- Pipeline validated, submitted to Azure ML Experiments, and monitored for completion
- Results collected across all child runs and aggregated into a comparison DataFrame
- Best model registered to **Azure ML Model Registry** as `flight-delay-predictor`

### 5. Azure ML Designer Pipeline (Visual/No-Code)

Built an equivalent pipeline visually in Azure ML Designer:

- Data ingestion from registered dataset
- Python Script execution for custom feature engineering
- Clip Values → Clean Missing Data → Select Columns
- Train/Test Split → Linear Regression → Train Model
- Score Model → Evaluate Model → Export Data

---

## Actual Experiment Run IDs (Azure ML)

```
flightdelayMlfolder_1770687135_06c7438e  (L2=0.0)
flightdelayMlfolder_1770687136_e5f7a907  (L2=0.2)
flightdelayMlfolder_1770687136_2a67c289  (L2=0.5)
flightdelayMlfolder_1770687137_19ff9e19  (L2=1.0)
flightdelayMlfolder_1770687138_d1622ab2  (L2=5.0)
flightdelayMlfolder_1770687138_476de6de  (L2=10.0)
flightdelayMlfolder_1770687139_0db96dae  (L2=20.0)
```

---

## Azure Services Used

| Service | How it was used |
|---|---|
| Azure ML Workspace | Central hub for all experiments and assets |
| Azure ML Compute Clusters | Provisioned `shortinstance` (STANDARD_DS3_V2) for remote training |
| Azure Blob Storage | Dataset storage and intermediate PipelineData outputs |
| Azure ML Datasets | Registered and versioned `flightdelaydata` and `flightdelayflitered` |
| Azure ML Experiments | Tracked metrics (R², MSE, L2 Rate) across all runs |
| Azure ML Pipelines | Orchestrated multi-step training workflow with PipelineData |
| Azure ML Model Registry | Registered best model (`flight-delay-predictor`) for deployment |
| Azure ML Designer | Built visual equivalent pipeline (no-code) |
| Curated Environment | `AzureML-sklearn-1.0-ubuntu20.04-py38-cpu` |

---

## Repository Structure

```
AzureML-FlightDelay/
├── notebooks/
│   ├── cluster_creation.ipynb       # Provision AmlCompute cluster
│   ├── loadandtransform.ipynb       # Data loading, EDA, feature engineering
│   ├── trainamodel.ipynb            # Basic training setup and experiment logging
│   ├── executor.ipynb               # Parallel hyperparameter sweep (7 L2 rates)
│   ├── pipelinerun.ipynb            # Multi-step Azure ML Pipeline
│   └── testlibrary.ipynb            # Workspace connectivity test
├── src/
│   ├── training.py                  # Training script (Ridge regression + metric logging)
│   └── pipelinerun.py               # Pipeline definition and submission script
├── designer/
│   └── pipeline_screenshot.png      # Azure ML Designer pipeline visual
└── README.md
```

---

## Key Skills Demonstrated

- **Cloud infrastructure**: Provisioning and managing AmlCompute clusters with auto-scaling
- **Azure ML SDK**: End-to-end use of `Workspace`, `Dataset`, `Experiment`, `ScriptRunConfig`, `Run`, `Pipeline`, `PipelineData`, `ComputeTarget`
- **Experiment tracking**: Logging hyperparameters and metrics across multiple runs for comparison
- **Parallel training**: Submitting multiple parameterised jobs simultaneously to a cloud cluster
- **Pipeline orchestration**: Chaining dependent steps with intermediate data handoff via `PipelineData`
- **Model registry**: Versioning and registering trained models for deployment readiness
- **No-code ML**: Building and validating equivalent pipelines in Azure ML Designer

---

## How to Reproduce

### Prerequisites

```bash
pip install azureml-sdk azureml-pipeline-core azureml-pipeline-steps
```

### Connect to Workspace

Download `config.json` from your Azure ML Studio workspace and place it in the project root.

```python
from azureml.core import Workspace
ws = Workspace.from_config()
```

### Run in Order

1. `cluster_creation.ipynb` — provision compute
2. `loadandtransform.ipynb` — prepare and register data
3. `executor.ipynb` — run hyperparameter sweep
4. `pipelinerun.ipynb` — run full orchestrated pipeline

---

## Certification Context

Built as coursework for **Microsoft DP-100: Designing and Implementing a Data Science Solution on Azure** — covering workspace management, data ingestion, model training, pipeline design, and deployment on Azure Machine Learning.

---

## Author

**Zalak Patel** — Data Analyst & ML Engineer

[LinkedIn](https://linkedin.com/in/zalak-patel-2989621a1) | [GitHub](https://github.com/zalakkkkk05) | pzalak1234@gmail.com
