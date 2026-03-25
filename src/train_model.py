import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def train_loan_predictor():
    """Train the AI model to predict loan approvals"""
    print("🤖 Training your loan prediction AI...")
    
    # Load the data we created
    df = pd.read_csv('data/raw/loan_applications.csv')
    
    # Prepare the data for AI training
    # Convert text categories to numbers
    encoders = {}
    
    for column in ['property_area', 'education', 'employment', 'marital_status']:
        encoder = LabelEncoder()
        df[f'{column}_encoded'] = encoder.fit_transform(df[column])
        encoders[column] = encoder
    
    # Select features (inputs) for the AI
    feature_columns = [
        'applicant_income', 'coapplicant_income', 'loan_amount', 
        'loan_term_months', 'credit_history', 'dependents',
        'property_area_encoded', 'education_encoded', 
        'employment_encoded', 'marital_status_encoded'
    ]
    
    # Separate inputs (X) and outputs (y)
    X = df[feature_columns]
    y = df['loan_approved']
    
    # Split data for training and testing
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create and train the AI model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Test the model accuracy
    accuracy = model.score(X_test, y_test)
    print(f"🎯 Model accuracy: {accuracy:.1%}")
    
    # Save the trained model
    os.makedirs('data/models', exist_ok=True)
    joblib.dump(model, 'data/models/loan_predictor.pkl')
    joblib.dump(encoders, 'data/models/encoders.pkl')
    joblib.dump(feature_columns, 'data/models/features.pkl')
    
    print("✅ AI model trained and saved!")
    return model

if __name__ == "__main__":
    train_loan_predictor()
