from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import numpy as np
import os
import logging
import json
from werkzeug.security import generate_password_hash, check_password_hash

# Configure logging for debugging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Custom JSON Encoder to handle NumPy types
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

# Create Flask app
app = Flask(__name__, template_folder='../templates', static_folder='../static')

# Configure Flask to use custom JSON encoder
app.json_encoder = CustomJSONEncoder

# Global variables for model and encoders
model = None
encoders = None
feature_columns = None

# Simple user store (username -> password hash)
users = {}

# Helpers for user management

def load_users():
    global users
    try:
        if os.path.exists('data/users.json'):
            with open('data/users.json', 'r') as f:
                users = json.load(f)
                logger.info("📁 Loaded existing user database")
        else:
            users = {}
            logger.info("📁 No user database found, starting fresh")
    except Exception as e:
        logger.error(f"❌ Failed to load users: {e}")
        users = {}


def save_users():
    try:
        os.makedirs(os.path.dirname('data/users.json'), exist_ok=True)
        with open('data/users.json', 'w') as f:
            json.dump(users, f)
            logger.info("📁 User database saved")
    except Exception as e:
        logger.error(f"❌ Failed to save users: {e}")

def load_models():
    """Load trained model and encoders"""
    global model, encoders, feature_columns
    
    try:
        model = joblib.load('data/models/loan_predictor.pkl')
        encoders = joblib.load('data/models/encoders.pkl')
        feature_columns = joblib.load('data/models/features.pkl')
        logger.info("✅ AI model loaded successfully!")
        return True
    except Exception as e:
        logger.error(f"❌ Error loading models: {e}")
        return False

def create_features(data):
    """Create the same features used during training"""
    # Create derived features (same as in training)
    data['total_income'] = float(data.get('applicant_income', 0)) + float(data.get('coapplicant_income', 0))
    data['loan_to_income_ratio'] = float(data.get('loan_amount', 0)) / data['total_income'] if data['total_income'] > 0 else 0
    data['emi'] = float(data.get('loan_amount', 0)) / float(data.get('loan_term_months', 1)) if float(data.get('loan_term_months', 1)) > 0 else 0
    
    # Banking domain features
    median_income = 50000  # Approximate median from training data
    data['high_income'] = 1 if data['total_income'] > median_income else 0
    data['low_loan_ratio'] = 1 if data['loan_to_income_ratio'] < 0.3 else 0
    data['risk_score'] = (
        data['high_income'] * 0.3 +
        data['low_loan_ratio'] * 0.25 +
        float(data.get('credit_history', 0)) * 0.35 +
        (1 if data.get('employment') == 'Salaried' else 0) * 0.1
    )
    
    return data

# Load models when the app starts
load_models()
# also load user database
load_users()

@app.route('/')
def home():
    """Show the main page"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Make loan approval prediction with enhanced features"""
    try:
        if model is None:
            return jsonify({'error': 'AI model not available. Please ensure the model is trained and saved.'}), 500
        
        # Get the form data
        data = request.json
        logger.info(f"📥 Received prediction request: {data}")
        
        # Validate required fields
        required_fields = [
            'applicant_income', 'coapplicant_income', 'loan_amount',
            'loan_term_months', 'credit_history', 'property_area',
            'education', 'employment', 'dependents', 'marital_status'
        ]
        
        for field in required_fields:
            if field not in data or data[field] == '':
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Convert numeric fields to proper types
        numeric_fields = ['applicant_income', 'coapplicant_income', 'loan_amount', 'loan_term_months', 'credit_history', 'dependents']
        for field in numeric_fields:
            try:
                data[field] = float(data[field])
            except (ValueError, TypeError):
                return jsonify({'error': f'Invalid numeric value for {field}'}), 400
        
        # Create enhanced features
        enhanced_data = create_features(data.copy())
        
        # Create DataFrame for prediction
        input_df = pd.DataFrame([enhanced_data])
        
        # Encode categorical variables (same as training)
        categorical_features = ['property_area', 'education', 'employment', 'marital_status']
        
        for column in categorical_features:
            if column in encoders:
                try:
                    encoded_value = encoders[column].transform([data[column]])[0]
                    input_df[f'{column}_encoded'] = int(encoded_value)
                except ValueError as e:
                    logger.error(f"Error encoding {column}: {e}")
                    return jsonify({'error': f'Invalid value for {column}: {data[column]}'}), 400
            else:
                logger.error(f"Encoder not found for {column}")
                return jsonify({'error': f'Encoder not available for {column}'}), 500
        
        # Prepare features for prediction (same order as training)
        try:
            prediction_features = input_df[feature_columns]
        except KeyError as e:
            logger.error(f"Missing feature columns: {e}")
            # Create any missing columns with default values
            for col in feature_columns:
                if col not in input_df.columns:
                    input_df[col] = 0.0
            prediction_features = input_df[feature_columns]
        
        # Make prediction
        prediction_proba = model.predict_proba(prediction_features)[0]
        prediction = model.predict(prediction_features)[0]
        
        # Calculate confidence and probabilities - ENSURE JSON SERIALIZABLE
        approval_probability = float(prediction_proba[1])
        rejection_probability = float(prediction_proba[0])
        confidence = float(max(prediction_proba))
        
        # Determine loan decision - CONVERT TO JSON SERIALIZABLE
        loan_approved = bool(int(prediction) == 1)  # Explicitly convert to Python bool
        
        # Format result - ENSURE ALL VALUES ARE JSON SERIALIZABLE
        result = {
            'prediction': '✅ Loan Approved!' if loan_approved else '❌ Loan Rejected',
            'approval_probability': approval_probability,
            'rejection_probability': rejection_probability,
            'confidence': confidence,
            'loan_approved': loan_approved,
            'risk_score': float(enhanced_data.get('risk_score', 0)),
            'loan_to_income_ratio': float(enhanced_data.get('loan_to_income_ratio', 0)),
            'total_income': float(enhanced_data.get('total_income', 0)),
            'emi': float(enhanced_data.get('emi', 0))
        }
        
        # Add detailed explanation for decision
        if loan_approved:
            result['message'] = "Your loan application has been approved based on your strong financial profile."
            if approval_probability > 0.8:
                result['strength'] = "Excellent"
            elif approval_probability > 0.6:
                result['strength'] = "Good"
            else:
                result['strength'] = "Fair"
        else:
            result['message'] = "Your loan application needs improvement in certain areas."
            result['recommendations'] = []
            
            # Provide improvement suggestions
            if float(enhanced_data.get('credit_history', 0)) == 0:
                result['recommendations'].append("Improve your credit history by paying bills on time")
            
            if float(enhanced_data.get('loan_to_income_ratio', 0)) > 0.5:
                result['recommendations'].append("Consider applying for a smaller loan amount")
            
            if float(enhanced_data.get('total_income', 0)) < 30000:
                result['recommendations'].append("Increase your monthly income or add a co-applicant")
        
        logger.info(f"📤 Prediction result: {result}")
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"❌ Prediction error: {str(e)}")
        return jsonify({
            'error': f'Prediction failed: {str(e)}',
            'message': 'Please check your input data and try again.'
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    encoders_status = "loaded" if encoders is not None else "not loaded"
    
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'encoders_status': encoders_status,
        'features_count': int(len(feature_columns)) if feature_columns is not None else 0
    })

@app.route('/model-info', methods=['GET'])
def model_info():
    """Get information about the loaded model"""
    if model is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    try:
        info = {
            'model_type': type(model).__name__,
            'feature_count': int(len(feature_columns)) if feature_columns is not None else 0,
            'feature_names': feature_columns.tolist() if feature_columns is not None else [],
            'encoders_available': list(encoders.keys()) if encoders else [],
            'model_params': {
                'n_estimators': int(getattr(model, 'n_estimators', 0)),
                'max_depth': int(getattr(model, 'max_depth', 0)) if getattr(model, 'max_depth', None) is not None else None,
                'random_state': int(getattr(model, 'random_state', 0)) if getattr(model, 'random_state', None) is not None else None
            }
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': f'Error getting model info: {str(e)}'}), 500


# ----- user authentication routes -----
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'GET':
        return render_template('signup.html')
    # POST
    username = request.form.get('username', '').strip().lower()
    password = request.form.get('password', '')
    if not username or not password:
        return "Username and password required", 400
    if username in users:
        return "Username already exists. Please choose another.", 400
    # hash password
    users[username] = generate_password_hash(password)
    save_users()
    return "Sign-up successful! <a href='/login'>Log in</a>"


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        return render_template('login.html')
    # POST
    username = request.form.get('username', '').strip().lower()
    password = request.form.get('password', '')
    if not username or not password:
        return "Username and password required", 400
    stored = users.get(username)
    if not stored or not check_password_hash(stored, password):
        return "Invalid credentials", 401
    # simple success page
    return f"Welcome back, {username}! <a href='/'>Go to application</a>"

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting LoanSmart Pro - AI-Powered Multilingual Banking Solution...")
    print("=" * 70)
    print("📍 Application URL: http://localhost:5000")
    print("🏥 Health Check: http://localhost:5000/health")
    print("ℹ️  Model Info: http://localhost:5000/model-info")
    print("=" * 70)
    
    # Check if models are loaded
    if model is None:
        print("⚠️  WARNING: Models not loaded. Please run:")
        print("   python src/data_generator.py")
        print("   python src/train_model.py")
        print("=" * 70)
    else:
        print("✅ Models loaded successfully!")
        print("🎯 Ready to make predictions!")
        print("=" * 70)
    
    # Run the Flask application
    app.run(
        debug=True,  # Set to False in production
        host='0.0.0.0',  # Allow external connections
        port=5000,
        threaded=True  # Handle multiple requests
    )
