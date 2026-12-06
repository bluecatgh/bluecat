# CPE 586 Final Project - Experiments

## Project
Predicting Concrete Compressive Strength from Mixture Composition and Curing Age Using Machine Learning.

## Dataset
UCI Concrete Compressive Strength Dataset.
- 1,030 observations
- 8 input features
- 1 regression target (MPa)

- Dataset DOI: https://doi.org/10.24432/C5PK67
- Original creator: I-Cheng Yeh (1998).
- License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)

## Machine Learning Models
1. Linear Regression
2. Random Forest Regression
3. XGBoost Regression

## How to Run
1. Install the required packages:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Open `Concrete_Strength_Experiments.ipynb` in Jupyter or VS Code.
3. Run all notebook cells in order.

## Experimental Results
The results folder contains:
- Model performance metrics
- Hyperparameter tuning results
- XGBoost hyperparameter sensitivity analysis
- Repeated experiments and confidence intervals
- Curing-age ablation
- Duplicate-controlled sensitivity analysis
- Computational time measurements
- Figures

## Benchmark Paper
Elhishi et al. (2023), Scientific Reports.
https://doi.org/10.1038/s41598-023-47169-7
