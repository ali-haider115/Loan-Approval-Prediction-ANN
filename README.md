# Loan Approval Prediction using ANN

## Project Overview
This project predicts whether a loan application will be approved or rejected using an Artificial Neural Network (ANN).

The model is developed using TensorFlow and Keras and deployed through a Streamlit web application.

## Technologies Used
- Python
- TensorFlow / Keras
- Artificial Neural Network (ANN)
- Pandas and NumPy
- Scikit-learn
- Joblib
- Streamlit

## Dataset
The project uses a loan dataset containing numerical and categorical features related to loan applications.

The target variable is `loan_status`, which represents the loan approval status.

## Model Architecture
The ANN model consists of:
- Input Layer
- Hidden Layer 1: 64 neurons (ReLU)
- Hidden Layer 2: 32 neurons (ReLU)
- Output Layer: 1 neuron (Sigmoid)

## Data Preprocessing
- Handling missing values
- Removing unnecessary ID column
- Encoding categorical features using One-Hot Encoding
- Splitting data into training and testing sets
- Feature scaling using StandardScaler

## Model Evaluation
The model is evaluated using:
- Accuracy
- Classification Report
- Confusion Matrix
- Test Loss

## Web Application
The Streamlit application allows users to:
- Enter loan application details.
- Select categorical information.
- Get loan approval predictions.
- View prediction probability and results.

## Project Structure
```text
Loan-Approval-Prediction-ANN/
│
├── app.py
├── train_model.py
├── loan_data.csv
├── requirements.txt
├── README.md
│
└── model/
    ├── ann_model.keras
    ├── scaler.pkl
    ├── feature_columns.pkl
    └── input_metadata.pkl
```

## Run Locally

Install the required libraries:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py
```

Run the Streamlit application:

```bash
streamlit run app.py
```

## Deployment
The application can be deployed using Streamlit Community Cloud.

## Conclusion
This project demonstrates the use of Artificial Neural Networks for loan approval prediction and provides an interactive web interface for making predictions.