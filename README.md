# Machine Learning — Course Projects (Fall 2024)

> Three applied ML projects from the Machine Learning course at the University of North Texas, Fall 2024.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange)](https://scikit-learn.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-2.x-FF6F00?logo=tensorflow)](https://tensorflow.org)
[![Course](https://img.shields.io/badge/UNT-Machine%20Learning%20Fall%202024-00853E)]()

**Team:** Tarun Sadarla (11804628) · Ramyasri Murugesan (11810784)

---

## Project 1 — Glass Identification using Classical ML

**Folder:** `project1-glass-identification/`

**Dataset:** UCI Glass Identification dataset (214 samples, 9 chemical composition features, 6 glass types)

**Objective:** Multi-class classification of glass types using classical ML models, with and without RBF kernel transformation. Study the effect of kernel-based feature mapping on separability.

### Methods

- **Preprocessing:** MinMax normalization of all 9 chemical features (RI, Na, Mg, Al, Si, K, Ca, Ba, Fe) to [0, 1]
- **t-SNE visualization** — before and after RBF kernel transformation to inspect class separability
- **RBF Kernel mapping** via `sklearn.metrics.pairwise.rbf_kernel` (γ = 0.9) to project features into a higher-dimensional space
- **Models trained and evaluated:**
  - Linear Perceptron (before and after RBF kernel)
  - Logistic Regression (before and after RBF kernel; also after scaling and with feature selection)
  - Multi-Layer Perceptron (MLP)
- **Feature importance analysis:** Identified the two least significant chemical features using Logistic Regression coefficients
- **Cross-validation:** RepeatedKFold with GridSearchCV for hyperparameter tuning
- **Evaluation:** Accuracy, confusion matrix, F1-score

### Tarun's Contributions
- KNN and Perceptron model implementation and evaluation
- RBF kernel transformation pipeline
- t-SNE visualization before and after kernel mapping
- Feature importance analysis and feature selection experiments

### Files
| File | Description |
|------|-------------|
| `ml-project1.ipynb` | Full notebook with all models, visualizations, and analysis |
| `data.csv` | Glass dataset exported from UCI (214 samples, 11 columns) |
| `report.pdf` | Final project report |
| `project_spec.pdf` | Project specification and requirements |

---

## Project 2 — Image Classification on CelebA using VGG16

**Folder:** `project2-celeba-vgg16/`

**Dataset:** [CelebA — Large-scale Face Attributes Dataset](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) (162,770 train / 19,962 val / 19,867 test images)

**Objective:** Fine-tune VGG16 on CelebA for gender classification and smiling/eye-width quartile analysis. Explore whether facial landmark metadata (mouth width, eye width) is predictive of specific attributes.

**Public notebook:** [kaggle.com/code/tarunsadarla/ml-project-2](https://www.kaggle.com/code/tarunsadarla/ml-project-2)

### Joint Work (Tarun + Ramyasri)
- Hyperparameter tuning using **KerasTuner** (neurons: 256/512, dropout: 0.3/0.4/0.5, optimizer: Adam/SGD)
- Early stopping (patience = 3) during hyperparameter search; 30 epochs for final training
- Best hyperparameters found: Dense(256), Dropout(0.5), Adam optimizer
- Data generator class for efficient batching of large-scale image data

### Tarun's Individual Contributions (R1 + R3a/b)

**R1 — Gender Classification:**
- Fine-tuned VGG16 for binary Male/Female classification on sampled dataset (10K train / 1K val / 1K test)
- Test accuracy: **0.9594** | Confusion matrix: TN=10,844 · FP=565 · FN=242 · TP=8,216

**R3a — Mouth Width → Smiling Classification (Q1 vs Q4):**
- Calculated mouth width index from CelebA landmark coordinates
- Divided dataset into Quartile 1 (narrowest mouths) and Quartile 4 (widest mouths)
- Trained separate VGG16 classifiers for Q1 and Q4; compared smiling classification accuracy across quartiles

**R3b — Conclusion on mouth width utility:**
- Used Precision as the primary evaluation metric to assess whether mouth width quartile is predictive of smiling status

### Ramyasri's Individual Contributions (R2 + R3c/d)
- R2: Multi-target classification (gender + age, 4 classes)
- R3c/d: Eye width analysis for female gender classification across Q1 and Q4

### Files
| File | Description |
|------|-------------|
| `ml-project2.ipynb` | Full notebook — all requirements (R1–R3) |
| `report.pdf` | Final project report with all results and analysis |
| `project_spec.pdf` | Project requirements (16 pages) |

---

## Project 3 — Bayesian Network: "Car Won't Start" Problem

**Folder:** `project3-bayesian-network/`

**Objective:** Build, visualize, and query a Bayesian Network representing causal relationships in a "Car Won't Start" diagnostic scenario.

### Problem Description
A directed acyclic graph (DAG) is constructed with 11 nodes representing variables in the car fault diagnosis:
`battery age → battery dead → battery flat → lights / gas gauge / Car won't start`
`alternator broken → no charging → battery flat`
`Fanbelt broken → no charging`
`battery flat + no oil → Car won't start`
`no oil → dipstick`

### Prior probabilities defined:
- P(battery age = Y) = 0.2
- P(alternator broken = Y) = 0.1
- P(Fanbelt broken = Y) = 0.3

### Requirements and Queries

**R1:** Build and visualize the Bayesian Network DAG using `networkx`

**R2:** Compute P(car won't start | +battery age)
by marginalizing over all intermediate variables (battery dead, battery flat, no charging, no oil)

**R3:** Compute P(+lights | +battery age)

**R4:** Compute P(+no charging | +alternator broken, +Fanbelt broken)

### Files
| File | Description |
|------|-------------|
| `ml-project3.ipynb` | Full notebook — DAG construction, CPT assignment, and all probability queries |
| `report.pdf` | Final project report |

---

## Repository Structure

```
ml-course-projects/
├── README.md
├── project1-glass-identification/
│   ├── ml-project1.ipynb      ← Classical ML, RBF kernel, feature importance
│   ├── data.csv               ← UCI Glass dataset (214 samples)
│   ├── report.pdf             ← Final report
│   └── project_spec.pdf       ← Project specification
├── project2-celeba-vgg16/
│   ├── ml-project2.ipynb      ← VGG16 fine-tuning, gender/smiling classification
│   ├── report.pdf             ← Final report with all results
│   └── project_spec.pdf       ← Project requirements (R1–R3)
└── project3-bayesian-network/
    ├── ml-project3.ipynb      ← Bayes net construction, CPTs, probability queries
    └── report.pdf             ← Final report
```

---

## Setup

All notebooks were run on [Kaggle](https://www.kaggle.com) (free GPU/CPU tier).

```bash
pip install scikit-learn tensorflow keras-tuner networkx matplotlib seaborn pandas numpy
```

For Project 2, the CelebA dataset is required:
```
/kaggle/input/celeba-dataset/
```

---

*Machine Learning Course — University of North Texas, Fall 2024*
*Instructor: Prof. Russel Pears*
