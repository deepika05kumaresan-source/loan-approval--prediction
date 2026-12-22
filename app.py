import pandas as pd
import numpy as np
from flask import Flask, render_template, request
import io
import base64
import matplotlib.pyplot as plt
import shap
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix, accuracy_score

app = Flask(__name__)

# Load dataset
df = pd.read_csv("loan_dataset_4000_biasfree.csv")

# Encode categorical columns
le_emp = LabelEncoder()
le_bank = LabelEncoder()
df['Employment_Type'] = le_emp.fit_transform(df['Employment_Type'])
df['Bank'] = le_bank.fit_transform(df['Bank'])
df['Loan_Status'] = df['Loan_Status'].map({'Rejected': 0, 'Approved': 1})

# Features & Target
X = df[['Income_Annum', 'Loan_Amount', 'Tenure_Months',
        'Employment_Type', 'Bank', 'CIBIL_Score', 'Interest_Rate']]
y = df['Loan_Status']

# Feature Scaling
sc = StandardScaler()
X_scaled = sc.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

# Initialize models
# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    criterion="entropy",
    max_depth=None,
    min_samples_split=2,
    class_weight='balanced',
    random_state=0
)
calibrated_rf = CalibratedClassifierCV(rf_model, method='sigmoid', cv=3)
calibrated_rf.fit(X_train, y_train)

# SVM
svm_model = SVC(kernel='rbf', class_weight='balanced', probability=False, random_state=42)
calibrated_svm = CalibratedClassifierCV(svm_model, method='sigmoid', cv=3)
calibrated_svm.fit(X_train, y_train)

# SHAP Explainers
rf_explainer = shap.TreeExplainer(rf_model.fit(X_train, y_train))
svm_explainer = shap.KernelExplainer(
    lambda x: calibrated_svm.predict_proba(x)[:, 1], 
    X_train[:50],  # Use a small subset for efficiency
    link="logit"
)

# Interest Rate Generator based on Employment Type
def generate_interest_rate(employment_type):
    if employment_type == 'Business':
        return np.random.uniform(6, 10)
    elif employment_type == 'Self-Employed':
        return np.random.uniform(8, 12)
    elif employment_type == 'Salaried':
        return np.random.uniform(10, 15)
    elif employment_type == 'Government':
        return np.random.uniform(5, 9)
    return 10.0  # Default fallback

# Home Route - Page 1: Front Page with Start Button
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

# Form Route - Page 2: Input Form
@app.route('/form', methods=['GET'])
def form():
    return render_template('form.html')

# Predict Route - Page 3: Prediction, Pie Chart, Explanation
@app.route('/predict', methods=['POST'])
def predict():
    # Get input data
    income_annum = float(request.form['Income_Annum'])
    loan_amount = float(request.form['Loan_Amount'])
    tenure_months = int(request.form['Tenure_Months'])
    employment_type = request.form['Employment_Type']
    bank = request.form['Bank']
    cibil_score = int(request.form['CIBIL_Score'])
    algorithm = request.form['Algorithm']

    # Generate interest rate
    interest_rate = generate_interest_rate(employment_type)

    # Encode categoricals
    emp_encoded = le_emp.transform([employment_type])[0]
    bank_encoded = le_bank.transform([bank])[0]

    # Create DataFrame
    external_data = pd.DataFrame([{
        'Income_Annum': income_annum,
        'Loan_Amount': loan_amount,
        'Tenure_Months': tenure_months,
        'Employment_Type': emp_encoded,
        'Bank': bank_encoded,
        'CIBIL_Score': cibil_score,
        'Interest_Rate': interest_rate
    }])

    # Scale
    external_scaled = sc.transform(external_data)

    # Select model based on user choice
    model = calibrated_rf if algorithm == 'Random Forest' else calibrated_svm
    explainer = rf_explainer if algorithm == 'Random Forest' else svm_explainer

    # Predict
    probability = model.predict_proba(external_scaled)[0][1] * 100
    prediction = model.predict(external_scaled)[0]

    status = "Approved ✅" if prediction == 1 else "Rejected ❌"

    # Pie Chart
    plt.figure(figsize=(6, 6))
    plt.pie([probability, 100 - probability],
            labels=['Approved Chance', 'Rejected Chance'],
            colors=['green', 'red'],
            autopct='%1.1f%%',
            startangle=90,
            explode=(0.1, 0))
    plt.title("Loan Approval Probability")
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    pie_chart_url = base64.b64encode(buf.getvalue()).decode('utf-8')
    plt.close()

    # SHAP Explainability
    shap_values = explainer.shap_values(external_scaled)
    if algorithm == 'Random Forest' and isinstance(shap_values, list):
        shap_for_instance = shap_values[1][0]  # Class 1 for RF
    else:
        shap_for_instance = shap_values[0]  # SVM or single array

    shap_for_instance = np.array(shap_for_instance).flatten()
    contrib = dict(zip(external_data.columns, shap_for_instance))
    sorted_contrib = sorted(contrib.items(), key=lambda x: abs(x[1]), reverse=True)

    top_negative = next(((f, v) for f, v in sorted_contrib if v < 0), None)
    top_positive = next(((f, v) for f, v in sorted_contrib if v > 0), None)

    if prediction == 1:
        reason = "Your loan was approved mainly because "
        if top_positive: reason += f"{top_positive[0]} supported approval"
        if top_negative: reason += f", even though {top_negative[0]} contributed to rejection"
    else:
        reason = "Your loan was rejected mainly because "
        if top_negative: reason += f"{top_negative[0]} had a negative impact"
        if top_positive: reason += f", even though {top_positive[0]} supported approval"
    reason += "."

    return render_template('result.html', status=status, probability=probability,
                           pie_chart_url=pie_chart_url, reason=reason,
                           interest_rate=interest_rate, algorithm=algorithm)

if __name__ == '__main__':
    app.run(debug=True)