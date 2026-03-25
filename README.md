# LoanSmart-Pro

LoanSmart-Pro is a Flask-based web app that predicts whether a loan application is likely to be approved using a trained machine learning model.

## Features

- Loan approval prediction through a web interface
- Model health and metadata endpoints
- Synthetic loan dataset generation
- Random Forest training pipeline
- Basic sign-up and login flow using hashed passwords

## Tech Stack

- Python
- Flask
- pandas
- NumPy
- scikit-learn
- joblib

## Project Structure

```text
LoanSmart-Pro/
├── data/
│   ├── models/
│   ├── raw/
│   └── users.example.json
├── src/
│   ├── app.py
│   ├── data_generator.py
│   └── train_model.py
├── templates/
│   ├── index.html
│   ├── login.html
│   └── signup.html
├── requirements.txt
└── README.md
```

## Setup

1. Clone the repository:

```bash
git clone https://github.com/Pranavkul11/LoanSmart-Pro.git
cd LoanSmart-Pro
```

2. Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Generate Data And Train The Model

Run these commands from the project root:

```bash
python src/data_generator.py
python src/train_model.py
```

This creates:

- `data/raw/loan_applications.csv`
- `data/models/loan_predictor.pkl`
- `data/models/encoders.pkl`
- `data/models/features.pkl`

## Run The Application

```bash
python src/app.py
```

Open the app in your browser:

- Main app: `http://localhost:5000`
- Health check: `http://localhost:5000/health`
- Model info: `http://localhost:5000/model-info`

## Input Features Used For Prediction

- Applicant income
- Coapplicant income
- Loan amount
- Loan term in months
- Credit history
- Property area
- Education
- Employment
- Dependents
- Marital status

## Notes

- `data/users.json` is intentionally ignored from git because it stores local login data.
- `data/users.example.json` is included as a safe placeholder.
- The current app uses synthetic training data generated locally.

## Future Improvements

- Add persistent database-backed authentication
- Improve model evaluation and reporting
- Add deployment configuration
- Add unit and integration tests

## License

This project is for educational and portfolio use.
