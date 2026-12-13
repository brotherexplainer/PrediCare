# PrediCare

### Explainable AI for Child Malnutrition Screening

**An academic machine learning prototype for identifying children who may require further nutritional assessment, using India's NFHS-5 survey data.**

[![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/Explainability-SHAP-6C63FF)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Demo-FF4B4B?logo=streamlit&logoColor=white)](https://predicare-ecs.streamlit.app)
![Status](https://img.shields.io/badge/Status-Research%20Prototype-blue)

[**Live Demo**](https://predicare-ecs.streamlit.app) · [Training Notebook](PrediCare.ipynb) · [Application Source](app.py) · [Evaluation Outputs](outputs/)

---

## Overview

Child malnutrition is a public health challenge that requires timely identification and appropriate follow-up. PrediCare explores how machine learning and explainable AI can support nutritional screening by combining child anthropometric measurements, maternal health indicators and household socioeconomic information.

The system estimates whether a child's current profile is consistent with anthropometric failure, highlights the features that contributed most to the model's prediction, and displays informational guidance and referral suggestions through a Streamlit interface.

PrediCare was developed as an undergraduate Electronics and Computer Science engineering project. It is a research and educational prototype, not a clinically validated product or a replacement for healthcare professionals.

## Key features

- **Risk screening:** Binary classification using a trained Random Forest model and a validation-selected decision threshold.
- **Explainable AI:** Individual SHAP explanations with the three most influential features and their direction of contribution.
- **Feature engineering:** Three composite scores representing household vulnerability, feeding quality and mother-child health.
- **ASHA Worker mode:** Structured assessment interface inspired by community health worker workflows, including follow-up and referral prompts.
- **Citizen mode:** Parent-facing interface with nutrition and government-scheme information.
- **Model evaluation:** Logistic Regression baseline, held-out test evaluation and exploratory subgroup performance analysis.
- **Interactive prototype:** Streamlit application backed by serialized model and preprocessing artifacts.

The current prototype's core screening workflow does not require a generative AI API. The Citizen mode contains an experimental chatbot interface and integration scaffold; an operational Gemini-powered assistant is planned for a future version and is not claimed as a completed feature.

## Dataset and target definition

| Item | Description |
| --- | --- |
| Data source | National Family Health Survey (NFHS-5), India |
| Survey period | 2019–2021 |
| Data files | Children's Recode (KR) and Individual Recode (IR) |
| Records in final modeling dataset | 232,920 |
| Model inputs | 23 features: 20 base features and 3 engineered features |
| Task | Binary classification |

The target represents **composite anthropometric failure**, defined in the notebook as the presence of at least one of the following conditions:

- Stunting: height-for-age z-score below −2.
- Underweight: weight-for-age z-score below −2.
- Wasting: weight-for-height z-score below −2.

The prototype uses the labels `AT RISK` and `NOT AT RISK` to communicate its model output. These labels refer to classification against the survey-derived target, not a validated forecast of future malnutrition or a clinical diagnosis.

The raw NFHS-5 microdata are not included in this repository. Eligible researchers can request access through [The DHS Program](https://dhsprogram.com/data/available-datasets.cfm), subject to its data-use conditions.

## Feature engineering

| Engineered feature | Purpose |
| --- | --- |
| Household Vulnerability Score | Summarizes wealth, sanitation, drinking water and cooking fuel indicators. |
| Feeding Quality Score | Combines breastfeeding duration and reported birth size as a simplified proxy. |
| Mother-Child Health Index | Combines maternal BMI, anemia and education indicators. |

These scores are project-specific engineered features, not independently validated clinical indices.

## System architecture

```mermaid
flowchart TD
    subgraph Training[Offline model development]
        A[NFHS-5 KR and IR data] --> B[Data cleaning and target construction]
        B --> C[Feature engineering]
        C --> D[70 / 15 / 15 stratified split]
        D --> E[Train preprocessing and models]
        E --> F[Logistic Regression baseline]
        E --> G[Random Forest]
        G --> H[Validation threshold selection]
        H --> I[Held-out test evaluation]
        I --> J[Serialized model artifacts]
    end
    subgraph Inference[Streamlit screening prototype]
        K[ASHA Worker or Citizen input] --> L[Feature engineering and scaling]
        J --> L
        L --> M[Random Forest inference]
        M --> N[Threshold-based screening result]
        M --> O[Per-record SHAP explanation]
        O --> P[Top 3 contributing features]
        N --> Q[Result and informational guidance]
        P --> Q
    end
```

## Model development and evaluation

The project compares a Logistic Regression baseline with a Random Forest classifier. The final model uses 100 trees, a maximum depth of 15 and a minimum of 10 samples per leaf. The final notebook uses a stratified train/validation/test split with a fixed random seed of 42.

| Dataset partition | Records | Share |
| --- | ---: | ---: |
| Training | 163,044 | 70% |
| Validation | 34,938 | 15% |
| Testing | 34,938 | 15% |
| **Total** | **232,920** | **100%** |

The classification threshold was selected on the validation set and evaluated on the held-out test set, rather than tuned directly against the final test labels.

### Final reported test results

| Metric | Logistic Regression | Random Forest (default) | Random Forest (optimized) |
| --- | ---: | ---: | ---: |
| Accuracy | 76.69% | 87.27% | **87.25%** |
| Recall | 74.01% | 88.83% | **89.69%** |
| Precision | — | 85.16% | 84.54% |
| F1-score | — | 86.96% | **87.04%** |
| Decision threshold | — | 0.5000 | **0.4928** |

*Source: the final 70/15/15 evaluation cell in [PrediCare.ipynb](PrediCare.ipynb). A dash indicates a value not reported in that final comparison.*

For a screening-oriented application, recall is particularly relevant because false negatives can result in missed follow-up. The optimized threshold increased observed recall by **0.86 percentage points** relative to the default Random Forest threshold, with a small trade-off in accuracy and precision.

These are experimental results from the recorded notebook outputs, not independent clinical performance estimates.

## Explainable AI

PrediCare uses SHAP (SHapley Additive exPlanations) with a tree-based explainer to compute feature contributions for each individual assessment. The application ranks contributions by absolute magnitude and displays the top three alongside their direction of influence.

The displayed percentage is a model-estimated class score, not a calibrated probability of future disease. SHAP contributions explain model behavior; they do not establish causality or prescribe treatment.

Exploratory artifacts are available in the [outputs directory](outputs/):

- [Feature importance](outputs/chart4_feature_importance.png)
- [SHAP summary visualization](outputs/shap_beeswarm.png)
- [SHAP feature importance](outputs/shap_importance.csv)
- [Wealth subgroup evaluation](outputs/fairness_wealth.csv)
- [Rural/urban subgroup evaluation](outputs/fairness_rural.csv)
- [Child sex subgroup evaluation](outputs/fairness_sex.csv)

Some visualizations and subgroup reports were produced during earlier experiments. They should not be interpreted as final-model evaluation results without regeneration on the final test partition.

## Application modes

| Mode | Current prototype functionality |
| --- | --- |
| ASHA Worker | Structured data entry, screening output, contributing factors, informational guidance and referral alerts. |
| Citizen | Parent-facing assessment, nutrition and scheme information, and an experimental assistant interface. |

Try the hosted prototype: **[predicare-ecs.streamlit.app](https://predicare-ecs.streamlit.app)**.

Use fictional or synthetic inputs when demonstrating the application; do not enter identifiable or sensitive child health information into the public demo.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, Logistic Regression, Random Forest, StandardScaler |
| Explainability | SHAP |
| Visualization | Matplotlib |
| Application | Streamlit |
| Experimentation | Jupyter Notebook |
| Model persistence | Pickle |

## Repository structure

```text
PrediCare/
├── app.py                    # Streamlit application and inference workflow
├── PrediCare.ipynb            # Data preparation, experiments and evaluation
├── models/
│   ├── rf_model.pkl           # Trained Random Forest
│   ├── scaler.pkl             # Fitted feature scaler
│   ├── feature_cols.pkl       # Ordered input feature schema
│   ├── optimal_threshold.pkl  # Selected classification threshold
│   ├── shap_explainer.pkl     # Serialized SHAP explainer
│   └── recommendations.pkl    # Informational action mappings
├── outputs/                  # Charts, SHAP and subgroup reports
├── requirements.txt          # Application dependencies
├── .gitignore
└── README.md
```

## Getting started

The core application can be launched using the saved model artifacts. Access to the raw survey data is not required for inference.

### 1. Clone the repository

```bash
git clone https://github.com/brotherexplainer/PrediCare.git
cd PrediCare
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate
```

### 3. Install application dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Launch the prototype

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

**Compatibility note:** The repository currently uses unpinned dependencies and serialized Python objects. A compatible scikit-learn/SHAP environment may be required to load the saved artifacts. Only load pickle files from a trusted source. The optional chatbot is not required for the screening workflow and is not configured by these instructions.

### Reproducing the training experiments

Request the authorized NFHS-5 KR and IR files, update the dataset paths in [PrediCare.ipynb](PrediCare.ipynb), and install the notebook-specific dependencies (including Jupyter and `pyreadstat`). The notebook contains historical experiments and currently requires local path and artifact adjustments for an end-to-end rerun. A fully automated training pipeline is planned rather than provided as a completed feature.

## Research limitations and responsible use

- The data are cross-sectional; the system has not demonstrated prediction of future malnutrition onset.
- Age, weight and height are both model inputs and quantities used to construct the anthropometric target. The measured performance therefore reflects screening against the current target, not an independent early-warning outcome.
- Missing or invalid target z-scores require more explicit handling; the current label construction can treat missing measurements as absence of failure.
- External validation, calibration, uncertainty estimation and final-model subgroup evaluation are needed before considering operational use.
- Subgroup performance differences must be investigated rather than taken as evidence of fairness.
- The informational recommendations and referral prompts are not medical advice. A low model score must never be used to rule out malnutrition or delay professional assessment.

## Roadmap

The following are proposed improvements for a future version, not existing product capabilities:

- [ ] Improve target eligibility rules and validate missing-data handling.
- [ ] Benchmark the model against direct anthropometric screening and evaluate a model without current height and weight inputs.
- [ ] Refactor the notebook into a reproducible, modular training pipeline and pin dependencies.
- [ ] Add automated inference tests, input validation and calibration analysis.
- [ ] Recompute subgroup metrics on the final model and conduct external validation.
- [ ] Develop a privacy-aware, grounded Gemini-powered nutrition information assistant with appropriate safety boundaries.
- [ ] Explore multilingual support and field usability in consultation with qualified domain experts.

## Acknowledgements

Developed as an undergraduate engineering team project by Amin Foujdar and the PrediCare team. The project acknowledges NFHS-5 and The DHS Program for the underlying survey data, and the open-source scientific Python community for the tools used in development.

## License and data use

No software license is currently declared in this repository. Public visibility does not imply permission to redistribute or reuse the code. NFHS-5 data access and reuse are governed separately by the dataset provider's terms.

## Medical disclaimer

PrediCare is an academic research prototype. It is not a medical device, diagnostic system, treatment recommendation engine or clinically validated risk prediction service. It should not be used to make independent decisions about a child's health. Consult qualified healthcare professionals for nutritional assessment and care.

---

**PrediCare — Making machine learning predictions more understandable for child nutrition screening.**
