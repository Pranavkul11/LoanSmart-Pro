import pandas as pd
import numpy as np
import os

def create_banking_data():
    """Create realistic loan application data"""
    print("Creating banking loan data...")
    
    # Set random seed for consistent results
    np.random.seed(42)
    
    # Create 1000 fake loan applications
    n_applications = 1000
    
    data = {
        'applicant_income': np.random.normal(50000, 20000, n_applications),
        'coapplicant_income': np.random.normal(20000, 15000, n_applications),
        'loan_amount': np.random.normal(150000, 50000, n_applications),
        'loan_term_months': np.random.choice([12, 24, 36, 48, 60], n_applications),
        'credit_history': np.random.choice([0, 1], n_applications, p=[0.2, 0.8]),
        'property_area': np.random.choice(['Urban', 'Semiurban', 'Rural'], n_applications),
        'education': np.random.choice(['Graduate', 'Not Graduate'], n_applications),
        'employment': np.random.choice(['Salaried', 'Self Employed'], n_applications),
        'dependents': np.random.choice([0, 1, 2, 3], n_applications),
        'marital_status': np.random.choice(['Married', 'Single'], n_applications)
    }
    
    # Convert to DataFrame
    df = pd.DataFrame(data)
    
    # Clean the data (remove negative values)
    df = df[df['applicant_income'] > 0]
    df = df[df['loan_amount'] > 1000]
    df['coapplicant_income'] = df['coapplicant_income'].clip(lower=0)
    
    # Create the approval decision (this is what banks actually consider)
    df['total_income'] = df['applicant_income'] + df['coapplicant_income']
    df['loan_to_income_ratio'] = df['loan_amount'] / df['total_income']
    
    # Banking logic for approval
    approval_score = (
        (df['credit_history'] * 0.4) +  # Credit history is very important
        (df['total_income'] > 40000).astype(int) * 0.3 +  # Good income
        (df['loan_to_income_ratio'] < 0.5).astype(int) * 0.2 +  # Reasonable loan amount
        (df['education'] == 'Graduate').astype(int) * 0.1  # Education helps
    )
    
    # Add some randomness to make it realistic
    df['loan_approved'] = (approval_score + np.random.normal(0, 0.15, len(df)) > 0.6).astype(int)
    
    return df

if __name__ == "__main__":
    # Create directories
    os.makedirs('data/raw', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    
    # Generate data
    loan_data = create_banking_data()
    
    # Save the data
    loan_data.to_csv('data/raw/loan_applications.csv', index=False)
    
    print(f"✅ Created {len(loan_data)} loan applications")
    print(f"📊 Approval rate: {loan_data['loan_approved'].mean():.1%}")
    print("💾 Data saved to data/raw/loan_applications.csv")
