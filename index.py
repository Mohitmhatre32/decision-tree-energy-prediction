import pandas as pd
import joblib
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from imblearn.over_sampling import SMOTE

def load(filepath: str) -> pd.DataFrame:
    """
    Loads data from a CSV file and engineers new features.

    Args:
        filepath (str): The path to the CSV file.

    Returns:
        pd.DataFrame: The DataFrame with the new 'T_diff' feature.
    """
    print("--- 1. Loading Data and Engineering Features ---")
    try:
        df = pd.read_csv(filepath)
        df['T_diff'] = df['T_out'] - df['T1']
        print("✅ Data loaded and 'T_diff' feature created successfully.")
        return df
    except FileNotFoundError:
        print(f"Error: The file at {filepath} was not found.")
        return None

def create_and_clean_data(df: pd.DataFrame) -> tuple:
    """
    Selects features (X) and creates the target (y), then cleans the data.

    Args:
        df (pd.DataFrame): The input DataFrame.

    Returns:
        tuple: A tuple containing the cleaned features (X), target (y), and label map.
    """
    print("\n--- 2. Creating and Cleaning Features & Target ---")

    X = df[['T1', 'T2', 'T3', 'RH_1', 'RH_out', 'lights', 'T_diff']]
    y = pd.cut(df['Appliances'], bins=[0, 60, 120, 300], labels=['Low', 'Medium', 'High'])

    valid_indices = y.notna()
    X = X[valid_indices]
    y = y[valid_indices]
    
  
    y_encoded = y.astype('category').cat.codes
    label_map = dict(enumerate(y.astype('category').cat.categories))
    
    print("✅ Features and target created, cleaned, and encoded.")
    return X, y_encoded, label_map

def prepare_data_for_training(X: pd.DataFrame, y: pd.Series) -> tuple:
    """
    Splits, balances (with SMOTE), and scales the data.

    Args:
        X (pd.DataFrame): The feature set.
        y (pd.Series): The encoded target variable.

    Returns:
        tuple: Contains X_train_scaled, X_test_scaled, y_train_res, y_test, and the scaler object.
    """
    print("\n--- 3. Splitting, Balancing, and Scaling Data ---")
  
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
 
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
 
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_res)
    X_test_scaled = scaler.transform(X_test)
    
    print("✅ Data prepared for training.")
    return X_train_scaled, X_test_scaled, y_train_res, y_test, scaler

def train_and_tune_model(X_train, y_train):
    """
    Defines, tunes (with GridSearchCV), and trains the Decision Tree model.

    Args:
        X_train: The scaled and resampled training features.
        y_train: The resampled training labels.

    Returns:
        The best trained DecisionTreeClassifier from the grid search.
    """
    print("\n--- 4. Training and Tuning the Model ---")
    param_grid = {
        'criterion': ['gini', 'entropy'],
        'max_depth': [8, 10, 12, 15, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 3, 5]
    }

    grid_search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        cv=5,
        n_jobs=-1,
        verbose=2
    )
    
    print("🚀 Starting Hyperparameter Tuning...")
    grid_search.fit(X_train, y_train)
    
    print(f"\n Best Parameters Found: {grid_search.best_params_}")
    return grid_search.best_estimator_

def evaluate_model(model, X_test, y_test, label_map):
    """
    Evaluates the model's performance and displays the results.

    Args:
        model: The trained model.
        X_test: The scaled test features.
        y_test: The test labels.
        label_map (dict): The mapping from numeric labels to text.
    """
    print("\n--- 5. Evaluating Model Performance ---")

    y_pred_encoded = model.predict(X_test)
    

    y_test_labels = pd.Series(y_test).map(label_map)
    y_pred = pd.Series(y_pred_encoded).map(label_map)
    

    acc = accuracy_score(y_test_labels, y_pred)
    print(f"\n Final Accuracy on Test Data: {acc:.4f}\n")
    print(" Classification Report:\n")
    print(classification_report(y_test_labels, y_pred))
    
    # --- IMPROVED Confusion Matrix Visualization for Clarity ---
    cm = confusion_matrix(y_test_labels, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_map.values(),
                yticklabels=label_map.values(),
                annot_kws={"size": 14})
    plt.title("Model Performance: What Really Happened vs. What the Model Guessed", fontsize=16, pad=20)
    plt.ylabel("Actual Energy Level (The Real Answer)", fontsize=12)
    plt.xlabel("Model's Prediction (The Guess)", fontsize=12)
    plt.show()

def save_artifacts(model, scaler, label_map):
    """
    Saves the final model, scaler, and label mapping to disk.
    """
    print("\n--- 6. Saving Final Model and Artifacts ---")
    joblib.dump(model, "decision_tree_model_tuned.pkl")
    joblib.dump(scaler, "scaler.pkl")
    joblib.dump(label_map, "label_mapping.pkl")
    print(" Model, scaler, and label map saved successfully!")

def main():

    filepath = "energydata_complete.csv"

    df = load(filepath)
    
    if df is not None:
        X, y_encoded, label_map = create_and_clean_data(df)
        X_train, X_test, y_train, y_test, scaler = prepare_data_for_training(X, y_encoded)
        best_model = train_and_tune_model(X_train, y_train)
        evaluate_model(best_model, X_test, y_test, label_map)
        save_artifacts(best_model, scaler, label_map)


if __name__ == '__main__':
    main()