# Feature Selection-Based Pattern Recognition for Early Warning Detection in Predictive Maintenance

## Project Overview
This project focuses on early warning detection for predictive maintenance using the NASA C-MAPSS turbofan engine degradation dataset.

The objective is to predict whether an engine is approaching failure within the next 30 operating cycles using sensor measurements and feature selection techniques.

## Problem Statement
Predictive maintenance helps identify potential equipment failures before they occur. This project develops a machine learning-based early warning system that classifies engine operating conditions into:

- **Warning:** Remaining Useful Life (RUL) ≤ 30 cycles
- **Non-Warning:** Remaining Useful Life (RUL) > 30 cycles

## Dataset
- Dataset: NASA C-MAPSS
- Subset: FD001
- Data type: Turbofan engine degradation simulation
- Input: Operational settings and sensor measurements
- Target: Binary early warning classification

Dataset source: [NASA Prognostics Data Repository](https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository/)

## Methodology

### Feature Selection Methods
Three feature selection approaches are compared:

1. **Mutual Information (MI)** – Filter-based feature selection
2. **Sequential Forward Selection (SFS)** – Wrapper-based feature selection
3. **L1-Regularized Logistic Regression** – Embedded feature selection

### Classification Model
An RBF-kernel Support Vector Machine (SVM) is used as the common classifier to evaluate the selected feature subsets.

### Evaluation Metrics
- Precision
- Recall
- F1-score
- Balanced Accuracy
- Confusion Matrix

## Results
The three feature selection methods achieved comparable test performance, with F1-scores around 0.79.

SFS selected a smaller feature subset while maintaining performance close to MI and L1, demonstrating the potential to reduce the number of required sensors without a major loss in predictive performance.

Detailed results and visualizations are available in the `results/` directory.

## Project Structure
- `src/` – Source code and feature selection implementations
- `data/` – Dataset instructions
- `results/` – Evaluation metrics and visualizations

## How to Run
1. Clone this repository.
2. Install the required Python libraries.
3. Download the NASA C-MAPSS FD001 dataset.
4. Place the dataset files in the required data directory.
5. Run the preprocessing and feature selection scripts.

## Team
Academic Pattern Recognition CCA project developed by a team of four students.

## Disclaimer
This project is developed for academic and educational purposes.