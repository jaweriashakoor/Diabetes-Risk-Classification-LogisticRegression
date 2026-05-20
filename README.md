<div align="center">

# <span style="color:#a855f7">Diabetes Risk Classification (Logistic Regression Models)</span>

![Python](https://img.shields.io/badge/Python-3.10%2B-1e293b?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-Machine_Learning-f7931e?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Dataframe-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-059669?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-a855f7?style=for-the-badge)

<br/>

<h3>
  <em>"Evaluating Categorical Class Proximities via Sigmoidal Activation Projections and ROC-AUC Curves"</em><br/>
</h3>

<br/>

[📌 Overview](#-overview) • [✨ Features](#-features) • [🚀 Pipeline Flow](#-pipeline-flow) • [⚙️ Installation](#%EF%B8%8F-installation) • [🧠 Mathematical Foundations](#-mathematical-foundations) • [🆚 Linear vs Logistic Regression](#-architectural-comparison-linear-vs-logistic-regression) • [🤝 Contributing](#-contributing)

</div>

---

## 📌 Overview

**Diabetes Risk Classification** is a supervised machine learning pipeline that implements a **Logistic Regression** classifier to evaluate and predict categorical patient diagnostic risks. Parsing structural clinical attributes (*age*, *waist circumference*, and *risk score*), this model maps multi-variable entry vectors onto a binary probability scale to distinguish between low/moderate risk profiles and high-risk classifications.

The model uses cross-validation tracking splitting rules, calculates continuous risk thresholds, isolates false positive trends against true positive captures, and renders a diagnostic **ROC Curve (Receiver Operating Characteristic)** to quantify accuracy through area-under-the-curve ($AUC$) math.

---

## ✨ Features

### 🎯 Core Capabilities
| Feature | Description |
|---|---|
| 🗃️ **Categorical Encoder Mapping** | Converts raw risk textual descriptions into structured numeric binary targets (`0` or `1`). |
| 🛡️ **Cross-Validation Splitting** | Isolates a $20\%$ hold-out evaluation test set via `train_test_split` to prevent data leakage. |
| 📈 **Sigmoidal Logit Projections** | Compresses linear equations between $0.0$ and $1.0$ to produce probabilistic outputs. |
| 📐 **ROC-AUC Boundary Mapping** | Evaluates true positive rates against false positives across multiple operational decision thresholds. |
| 🎨 **Performance Visualization** | Generates a clean ROC curve dashboard alongside a baseline random-guessing threshold line. |

### 🌟 Design Highlights
- 🧠 **Supervised Classification Blueprint** — Learns clear diagnostic boundaries from structured historical features.
- ⚡ **Probabilistic Confidence Ingestion** — Uses `predict_proba` to extract underlying continuous metrics rather than basic hard discrete values.
- ⚙️ **Production-Ready Evaluation Hooks** — Includes commented infrastructure to cleanly toggle complete binary confusion matrices on demand.

---

## 🚀 Pipeline Flow

┌─────────────────────────────────────────────────────────┐│               CLINICAL DIABETES DATASET INGESTION       ││        (Features: Age, Waist CM, Risk Score | Target)   │└─────────────────────────────────────────────────────────┘│▼[ Binary Target Encoding (High Risk -> 1 | Else -> 0) ]│▼┌───────────────────────────────────────────────────────┐│               TRAIN-TEST MATRIX VALIDATION            ││     Partition Input Array Matrices (80% Train | 20% Test) │└───────────────────────────┬───────────────────────────┘│▼[ Model Fitting via Logit Likelihood Maximization ]│▼┌───────────────────────────────────────────────────────┐│             PROBABILISTIC INFERENCE ENGINE            ││    Extract Continuous Risk Scores vs Discrete Classes │└───────────────────────────┬───────────────────────────┘│▼┌─────────────────────────────────────────────────────────┐│               DIAGNOSTIC VISUALIZATION MATRIX           ││                                                         ││   Render: Matplotlib 2D ROC Sensitivity Canvas          ││   Metric: Area Under Curve (AUC) Accuracy Evaluation     ││   Layout: Diagonal Reference Line for Random Chance     │└─────────────────────────────────────────────────────────┘
---

## ⚙️ Installation

### Prerequisites

Make sure your local computer has these foundational software components set up:
- Python 3.10+
- Git

---

### 🔧 Step-by-Step Setup

**1. Clone the Repository**
```bash
git clone [https://github.com/jaweriashakoor/Diabetes-Risk-Classification-LogisticRegression.git](https://github.com/jaweriashakoor/Diabetes-Risk-Classification-LogisticRegression.git)
cd Diabetes-Risk-Classification-LogisticRegression
2. Create a Virtual EnvironmentBashpython -m venv myenv

# Windows (PowerShell)
.\myenv\Scripts\Activate.ps1

# Linux / macOS
source myenv/bin/activate
3. Install DependenciesBashpip install numpy pandas scikit-learn matplotlib
4. Execute the Classification Pipeline ScriptBashpython logistic_regression_risk.py
🧠 Mathematical FoundationsThe Sigmoid/Logistic FunctionUnlike linear regression, which outputs any continuous number, Logistic Regression maps its predictions between $0$ and $1$. It forces a linear model combination through the Sigmoid Activation Function:$$P(y=1 \mid x) = \sigma(z) = \frac{1}{1 + e^{-z}}$$Where $z$ is the linear regression combination of features:$$z = \beta_0 + \beta_1(\text{age}) + \beta_2(\text{waist\_cm}) + \beta_3(\text{risk\_score})$$Model Optimization via Log-LikelihoodTo discover the absolute best parameter weights, the training loop optimizes a Binary Cross-Entropy Loss function (also known as Log-Loss) using maximum likelihood estimation:$$\text{Log Loss} = -\frac{1}{n}\sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i) \right]$$When an entry's assigned risk probability $\hat{y}_i$ crosses above $0.5$, the model predicts a classification target of 1 (High Risk).Evaluating the ROC Curve MatrixThe visual ROC Curve measures performance across all possible classification thresholds by tracking two changing metrics on a 2D plane:True Positive Rate (TPR / Sensitivity): $\frac{TP}{TP + FN}$False Positive Rate (FPR / 1 - Specificity): $\frac{FP}{FP + TN}$A perfect classifier curves completely into the top-left corner, yielding an Area Under the Curve ($AUC$) score of $1.0$.🆚 Architectural Comparison: Linear vs Logistic RegressionSince you have implemented both regression paradigms in your portfolio, here is how their core systems differ:Operational MetricLinear RegressionLogistic RegressionTarget Variable TypeContinuous numerical values (e.g., Property Price).Categorical discrete indices (e.g., Clinical Risk).Output BoundariesMathematical ranges spanning from $-\infty$ to $+\infty$.Strictly locked boundaries between $0.0$ and $1.0$.Core Equation CurveStraight line projection plane.S-shaped Sigmoidal probability curve.Cost FunctionResidual Sum of Squares ($RSS$).Binary Cross-Entropy (Log-Likelihood Loss).🤝 ContributingContributions help keep our open-source tools robust, optimized, and ready for development!Bash# 1. Fork the Project Repository
# 2. Setup your feature branch
git checkout -b feature/l2-regularization-tuning

# 3. Commit functional updates
git commit -m "Add: Evaluate hyperparameter C strengths to prevent classification overfitting"

# 4. Push updates to origin branch
git push origin feature/l2-regularization-tuning

# 5. Open a Pull Request
📄 LicenseThis classification codebase is distributed as open-source software under the terms of the MIT License.
