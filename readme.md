# Predicting Appliance Energy Consumption with a Tuned Decision Tree

<p align="left">
  <a href="https://www.python.org" target="_blank"> <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/> </a>
  <a href="https://scikit-learn.org/" target="_blank"> <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-Learn"/> </a>
  <a href="https://pandas.pydata.org/" target="_blank"> <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/> </a>
  <a href="https://seaborn.pydata.org/" target="_blank"> <img src="https://img.shields.io/badge/seaborn-3776AB?style=for-the-badge&logo=seaborn&logoColor=white" alt="Seaborn"/> </a>
</p>

This project demonstrates a complete, end-to-end machine learning pipeline to predict household appliance energy consumption. The consumption is classified into 'Low', 'Medium', and 'High' categories using a **Decision Tree Classifier** that has been highly optimized with **GridSearchCV** for hyperparameter tuning.

The entire process, from data loading to model saving, is encapsulated in a single, well-structured Python script. It showcases key data science practices including feature engineering, handling class imbalance with **SMOTE**, and model evaluation.

## Table of Contents
- [Project Overview](#project-overview)
- [Key Features](#key-features)
- [Dataset](#dataset)
- [The Machine Learning Pipeline](#the-machine-learning-pipeline)
- [How to Run This Project](#how-to-run-this-project)
- [Results and Evaluation](#results-and-evaluation)
- [File Structure](#file-structure)
- [License](#license)

## Project Overview

The goal is to build an accurate model that classifies the energy consumption level of household appliances based on environmental sensor data (temperature and humidity). By classifying usage into three simple bins, the model provides practical insights for energy management.

## Key Features

- **Model**: A `DecisionTreeClassifier` is used as the core predictive model.
- **Hyperparameter Tuning**: `GridSearchCV` automates the search for the optimal model parameters, significantly boosting accuracy.
- **Class Imbalance Handling**: **SMOTE** is used to create synthetic data for minority classes, ensuring the model learns from a balanced dataset.
- **Feature Engineering**: A new `T_diff` feature is created to improve the model's predictive power.
- **Modular Code in a Single File**: The script is organized into logical functions for data loading, preprocessing, training, and evaluation, making it clean and readable.
- **Rich Evaluation**: The model's performance is analyzed with an accuracy score, a detailed classification report, and a user-friendly confusion matrix.
- **Model Persistence**: The final tuned model, scaler, and label mappings are saved using `joblib` for future use.

## Dataset

This project uses the **Appliances Energy Prediction Dataset** from the UCI Machine Learning Repository.

- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction)
- **Features Used**: Indoor/outdoor temperature, humidity readings, and lights status.
- **Target Variable**: `Appliances` (energy use in Wh), which is categorized into three classes.

## The Machine Learning Pipeline

The script follows a structured pipeline, organized into the following functions:

1.  **`load_and_engineer_features()`**: Loads the dataset and creates the `T_diff` feature.
2.  **`create_and_clean_data()`**: Selects features (X), bins the target (y), and removes invalid rows.
3.  **`prepare_data_for_training()`**: Splits the data, applies SMOTE to the training set, and scales the features.
4.  **`train_and_tune_model()`**: Runs `GridSearchCV` to find the best Decision Tree hyperparameters and trains the final model.
5.  **`evaluate_model()`**: Generates the accuracy score, classification report, and the confusion matrix plot.
6.  **`save_artifacts()`**: Saves the final model and helper objects to disk.

## How to Run This Project

### Prerequisites
- Python 3.7+
- Pip (Python package installer)

### Installation & Execution
1.  **Clone the repository:**
    ```bash
    git clone https://github.com/Mohitmhatre32/decision-tree-energy-prediction.git
    cd decision-tree-energy-prediction
    ```

2.  **Create a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required libraries from `requirements.txt`:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Place the dataset:**
    Ensure the `energydata_complete.csv` file is in the root directory.

5.  **Run the script:**
    ```bash
    python index.py
    ```
The script will execute the entire pipeline, print the results, display the confusion matrix, and save the model files.

## Results and Evaluation

The tuned model achieves a significant improvement over a baseline model. The final performance on the unseen test data is as follows:

- **Accuracy Score**: **`PASTE YOUR ACCURACY HERE (e.g., 0.7350)`**

- **Classification Report**:

precision    recall  f1-score   support

      High       0.44      0.55      0.49       387
       Low       0.85      0.84      0.84      2154
    Medium       0.64      0.61      0.63      1180

  accuracy                           0.74      3721
 macro avg       0.64      0.67      0.65      3721


## File Structure

The project is organized with the following file structure:

-   **`assets/`**: Contains visual assets.
    -   `confusion_matrix.png`
-   **`decision_tree_model_tuned.pkl`**: The saved, trained Decision Tree model.
-   **`scaler.pkl`**: The saved StandardScaler object.
-   **`label_mapping.pkl`**: The saved label mapping dictionary.
-   **`energydata_complete.csv`**: The dataset file.
-   **`index.py`**: The main Python script.
-   **`requirements.txt`**: The list of project dependencies.
-   **`README.md`**: This documentation file.




### Project Info
<p align="left">
  <img src="https://img.shields.io/badge/license-MIT-yellow?style=for-the-badge" alt="License">
</p>