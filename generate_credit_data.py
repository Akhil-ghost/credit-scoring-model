import numpy as np
import pandas as pd
import os

def generate_credit_dataset(num_samples=1500, random_seed=42):
    np.random.seed(random_seed)
    
    print(f"Generating synthetic credit scoring dataset with {num_samples} samples...")
    
    # 1. Age (18 to 75)
    age = np.random.randint(18, 76, size=num_samples)
    
    # 2. Employment Duration (Years). Must be less than (Age - 18)
    employment_duration = []
    for a in age:
        max_duration = max(0, a - 18)
        # Random duration, weighted towards lower values but can be up to max_duration
        val = np.random.exponential(scale=7.0)
        val = min(val, max_duration)
        employment_duration.append(round(val, 1))
    employment_duration = np.array(employment_duration)
    
    # 3. Annual Income (Log-normal distribution to resemble realistic income distribution)
    # Mean around 65k, standard deviation around 35k
    raw_income = np.random.lognormal(mean=11.0, sigma=0.5, size=num_samples)
    annual_income = np.clip(raw_income, 15000, 300000).round(2)
    
    # 4. Credit Score History (300 to 850)
    # Initially generate normally, then we will refine it to correlate with missed payments
    credit_score = np.random.normal(loc=650, scale=90, size=num_samples)
    credit_score = np.clip(credit_score, 300, 850).astype(int)
    
    # 5. Missed Payments in Last 2 Years
    # Strongly dependent on credit score (lower score = higher probability of missed payments)
    missed_payments = []
    for cs in credit_score:
        if cs < 500:
            lam = 2.5
        elif cs < 600:
            lam = 1.2
        elif cs < 700:
            lam = 0.4
        else:
            lam = 0.08
        val = np.random.poisson(lam)
        missed_payments.append(min(val, 10))
    missed_payments = np.array(missed_payments)
    
    # Adjust credit score down for missed payments to make features consistent
    credit_score = credit_score - (missed_payments * 25)
    credit_score = np.clip(credit_score, 300, 850)
    
    # 6. Total Debt
    # Debt is often higher for higher income, but also has random variation
    debt_fraction = np.random.beta(a=2, b=5, size=num_samples) # centered around 0.2-0.3
    total_debt = (annual_income * debt_fraction).round(2)
    
    # 7. Debt to Income Ratio
    debt_to_income = (total_debt / annual_income).round(4)
    
    # 8. Credit Utilization Ratio (0.0 to 1.0)
    # Higher utilization correlates with lower credit score and higher debt
    credit_utilization = []
    for cs in credit_score:
        if cs < 550:
            mean_util = 0.75
        elif cs < 680:
            mean_util = 0.45
        else:
            mean_util = 0.20
        val = np.random.normal(loc=mean_util, scale=0.15)
        credit_utilization.append(np.clip(val, 0.02, 0.99).round(2))
    credit_utilization = np.array(credit_utilization)
    
    # 9. Number of Open Accounts (1 to 20)
    num_accounts = np.random.poisson(lam=6.5, size=num_samples)
    num_accounts = np.clip(num_accounts, 1, 20)
    
    # 10. Generate Target: Creditworthy (Binary classification: 1=Low risk, 0=High risk)
    # Formula based on logistic function to determine probability of default
    # Positive scores increase creditworthiness, negative scores decrease it
    z = (
        0.008 * (credit_score - 620) +
        0.12 * employment_duration +
        0.000015 * (annual_income - 60000) -
        3.5 * debt_to_income -
        0.8 * missed_payments -
        2.5 * credit_utilization +
        0.01 * (age - 35)
    )
    
    # Convert log-odds to probability
    prob = 1 / (1 + np.exp(-z))
    
    # Class assignment with Bernoulli trials
    creditworthy = np.random.binomial(n=1, p=prob)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Annual_Income': annual_income,
        'Credit_Score_History': credit_score,
        'Total_Debt': total_debt,
        'Debt_to_Income_Ratio': debt_to_income,
        'Number_of_Open_Accounts': num_accounts,
        'Missed_Payments_Last_2_Years': missed_payments,
        'Employment_Duration_Years': employment_duration,
        'Credit_Utilization_Ratio': credit_utilization,
        'Creditworthy': creditworthy
    })
    
    # Ensure folder exists
    output_path = 'credit_scoring_data.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully and saved to: {output_path}")
    print(f"Dataset distribution: {df['Creditworthy'].value_counts(normalize=True).to_dict()}")
    return df

if __name__ == "__main__":
    generate_credit_dataset()
