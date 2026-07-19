import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib
import json

def train_and_evaluate():
    print("Loading credit scoring dataset...")
    # Load dataset
    df = pd.read_csv('credit_scoring_data.csv')
    
    # Split features and target
    X = df.drop(columns=['Creditworthy'])
    y = df['Creditworthy']
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Preprocessing
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save the scaler
    joblib.dump(scaler, 'credit_scaler.joblib')
    print("StandardScaler saved to: credit_scaler.joblib")
    
    # Define models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss', n_estimators=100)
    }
    
    metrics_summary = {}
    best_f1 = 0
    best_model = None
    best_model_name = ""
    
    print("\nTraining and evaluating models...")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        
        # Predict
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        print(f"{name} Results:")
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {auc:.4f}")
        
        metrics_summary[name] = {
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'roc_auc': auc,
            'confusion_matrix': cm
        }
        
        # Select best model based on F1-score
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} (F1-score: {best_f1:.4f})")
    
    # Save the best model
    joblib.dump(best_model, 'credit_model.joblib')
    print("Best model saved to: credit_model.joblib")
    
    # Save metrics summary to file for dashboard access
    with open('credit_metrics.json', 'w') as f:
        json.dump({
            'best_model_name': best_model_name,
            'metrics': metrics_summary
        }, f, indent=4)
    print("Metrics summary saved to: credit_metrics.json")

if __name__ == "__main__":
    train_and_evaluate()
