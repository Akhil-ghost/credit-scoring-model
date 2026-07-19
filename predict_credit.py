import joblib
import pandas as pd
import numpy as np

def run_sample_predictions():
    # Load model and scaler
    try:
        model = joblib.load('credit_model.joblib')
        scaler = joblib.load('credit_scaler.joblib')
    except FileNotFoundError:
        print("Model or Scaler not found! Please run train_credit_model.py first.")
        return

    # Define two test profiles
    # 1. Strong profile: High income, high credit score, low utilization, zero missed payments
    # 2. High-risk profile: Low income, low credit score, high utilization, multiple missed payments
    
    profiles = [
        {
            "Name": "Alice (Strong Profile)",
            "Age": 38,
            "Annual_Income": 85000.0,
            "Credit_Score_History": 740,
            "Total_Debt": 12000.0,
            "Number_of_Open_Accounts": 5,
            "Missed_Payments_Last_2_Years": 0,
            "Employment_Duration_Years": 8.0,
            "Credit_Utilization_Ratio": 0.15
        },
        {
            "Name": "Bob (High-Risk Profile)",
            "Age": 25,
            "Annual_Income": 30000.0,
            "Credit_Score_History": 480,
            "Total_Debt": 22000.0,
            "Number_of_Open_Accounts": 8,
            "Missed_Payments_Last_2_Years": 4,
            "Employment_Duration_Years": 1.2,
            "Credit_Utilization_Ratio": 0.85
        }
    ]

    print("=" * 60)
    print("         CREDITWORTHINESS TERMINAL INFERENCE RUN          ")
    print("=" * 60)

    for p in profiles:
        # Calculate DTI
        dti = round(p["Total_Debt"] / p["Annual_Income"], 4)
        
        # Format input data
        input_data = pd.DataFrame({
            'Age': [p["Age"]],
            'Annual_Income': [p["Annual_Income"]],
            'Credit_Score_History': [p["Credit_Score_History"]],
            'Total_Debt': [p["Total_Debt"]],
            'Debt_to_Income_Ratio': [dti],
            'Number_of_Open_Accounts': [p["Number_of_Open_Accounts"]],
            'Missed_Payments_Last_2_Years': [p["Missed_Payments_Last_2_Years"]],
            'Employment_Duration_Years': [p["Employment_Duration_Years"]],
            'Credit_Utilization_Ratio': [p["Credit_Utilization_Ratio"]]
        })
        
        # Scale and predict
        scaled_input = scaler.transform(input_data)
        prediction = model.predict(scaled_input)[0]
        probabilities = model.predict_proba(scaled_input)[0]
        
        print(f"\nEvaluating Profile: {p['Name']}")
        print(f"  - Age: {p['Age']} yrs, Income: ${p['Annual_Income']:.2f}, Credit Score: {p['Credit_Score_History']}")
        print(f"  - Total Debt: ${p['Total_Debt']:.2f}, DTI Ratio: {dti:.2%}")
        print(f"  - Missed Payments: {p['Missed_Payments_Last_2_Years']}, Utilization: {p['Credit_Utilization_Ratio']:.1%}")
        print("-" * 40)
        
        if prediction == 1:
            print(f"  VERDICT: APPROVED [YES] (Probability of Creditworthy: {probabilities[1]:.2%})")
        else:
            print(f"  VERDICT: REJECTED [NO] (Probability of Creditworthy: {probabilities[1]:.2%})")
            
    print("=" * 60)

if __name__ == "__main__":
    run_sample_predictions()
