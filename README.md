# Predictive Modeling Using Machine Learning

An interactive app for training supervised machine-learning models on a CSV
dataset and evaluating them on held-out test data.

## Run locally

1. Install Python 3.10 or later.
2. From this folder, install the dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

3. Start the app:

   ```powershell
   streamlit run app.py
   ```

## Use the app

- Choose a built-in sample dataset or upload a labeled CSV.
- Select the prediction task, target column, input features, algorithm, and test
  split.
- Classification supports logistic regression, decision trees, and random
  forests. It reports accuracy and weighted precision, recall, and F1, and
  displays a confusion matrix and one-vs-rest ROC curves when the test split
  contains the required classes.
- Regression supports linear regression, decision trees, and random forests. It
  reports MAE, RMSE, and R² and plots actual versus predicted values.
- Download the held-out test rows with their actual and predicted targets.

Numeric missing values are imputed with the training-set median. Categorical
missing values are imputed with the training-set most frequent value, and
categorical features are one-hot encoded. Preprocessing is fitted only on the
training split.
