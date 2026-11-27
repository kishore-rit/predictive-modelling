from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split


st.set_page_config(page_title="Predictive Modeling", page_icon="📊", layout="wide")
st.title("Predictive Modeling Using Machine Learning")
st.write(
    "Upload a labeled CSV to train and evaluate a model. Choose a target column, "
    "select a supervised learning task, and compare the results on held-out data."
)


def load_sample(task: str) -> pd.DataFrame:
    if task == "Classification":
        sample = load_breast_cancer(as_frame=True)
    else:
        sample = load_diabetes(as_frame=True)
    frame = sample.data.copy()
    frame["target"] = sample.target
    return frame


def build_pipeline(
    model_name: str,
    task: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    transformers = []
    if numeric_columns:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_columns))
    if categorical_columns:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(transformers=transformers)
    if task == "Classification":
        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=2000, class_weight="balanced"
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42, class_weight="balanced"
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                class_weight="balanced_subsample",
                n_jobs=-1,
            ),
        }
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(
                n_estimators=300, random_state=42, n_jobs=-1
            ),
        }

    return Pipeline(
        [("preprocessor", preprocessor), ("model", models[model_name])]
    )


with st.sidebar:
    st.header("Data and model")
    data_source = st.radio("Data source", ["Sample dataset", "Upload CSV"])

    if data_source == "Sample dataset":
        task = st.selectbox("Prediction task", ["Classification", "Regression"])
        data = load_sample(task)
        st.caption(
            "Sample data: breast cancer diagnosis (classification) or diabetes "
            "progression (regression)."
        )
    else:
        uploaded_file = st.file_uploader("Upload a labeled CSV file", type=["csv"])
        if uploaded_file is None:
            st.info("Upload a CSV to configure and train a model.")
            st.stop()
        try:
            data = pd.read_csv(uploaded_file)
        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
        ) as exc:
            st.error(f"Could not read this CSV file: {exc}")
            st.stop()
        if data.empty:
            st.error("The uploaded CSV has no rows.")
            st.stop()
        task = st.selectbox("Prediction task", ["Classification", "Regression"])

    if data.shape[1] < 2:
        st.error("The dataset needs at least one feature column and one target column.")
        st.stop()

    target_column = st.selectbox(
        "Target column",
        options=list(data.columns),
        index=list(data.columns).index("target")
        if "target" in data.columns
        else len(data.columns) - 1,
    )
    feature_columns = st.multiselect(
        "Feature columns",
        options=[column for column in data.columns if column != target_column],
        default=[column for column in data.columns if column != target_column],
    )

    if task == "Classification":
        model_name = st.selectbox(
            "Algorithm",
            ["Logistic Regression", "Decision Tree", "Random Forest"],
        )
    else:
        model_name = st.selectbox(
            "Algorithm", ["Linear Regression", "Decision Tree", "Random Forest"]
        )

    test_size = st.slider(
        "Test data (%)", min_value=10, max_value=50, value=20, step=5
    )

if not feature_columns:
    st.error("Select at least one feature column.")
    st.stop()

model_data = data[[*feature_columns, target_column]].copy()
model_data = model_data.dropna(subset=[target_column])
if task == "Regression":
    model_data[target_column] = pd.to_numeric(
        model_data[target_column], errors="coerce"
    )
    model_data = model_data.dropna(subset=[target_column])

if len(model_data) < 4:
    st.error("At least four rows with a valid target are needed to split the data.")
    st.stop()

X = model_data[feature_columns].copy()
y = model_data[target_column]
for column in X.select_dtypes(include=["datetime", "datetimetz"]).columns:
    X[column] = X[column].astype("string")

if task == "Classification" and y.nunique() < 2:
    st.error("Classification requires at least two distinct target classes.")
    st.stop()

n_test = math.ceil(len(model_data) * test_size / 100)
n_train = len(model_data) - n_test
stratify = None
if task == "Classification":
    class_counts = y.value_counts()
    n_classes = len(class_counts)
    if (
        class_counts.min() >= 2
        and n_test >= n_classes
        and n_train >= n_classes
    ):
        stratify = y
    else:
        st.warning(
            "The selected split cannot preserve every class in both sets. "
            "The data will be split without stratification."
        )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size / 100,
    random_state=42,
    stratify=stratify,
)

if task == "Classification" and y_train.nunique() < 2:
    st.error("The training split contains only one class. Increase the dataset size.")
    st.stop()

numeric_columns = list(X.select_dtypes(include=["number"]).columns)
categorical_columns = [column for column in X.columns if column not in numeric_columns]
pipeline = build_pipeline(
    model_name, task, numeric_columns, categorical_columns
)
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

st.subheader("Dataset")
left, middle, right = st.columns(3)
left.metric("Rows used", f"{len(model_data):,}")
middle.metric("Features", f"{len(feature_columns):,}")
right.metric(
    "Target",
    f"{target_column} ({y.nunique()} classes)" if task == "Classification" else target_column,
)
st.dataframe(data.head(10), use_container_width=True)

st.subheader("Test-set performance")
if task == "Classification":
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="weighted", zero_division=0
    )
    score_columns = st.columns(4)
    score_columns[0].metric("Accuracy", f"{accuracy_score(y_test, predictions):.3f}")
    score_columns[1].metric("Weighted precision", f"{precision:.3f}")
    score_columns[2].metric("Weighted recall", f"{recall:.3f}")
    score_columns[3].metric("Weighted F1", f"{f1:.3f}")

    chart_column, roc_column = st.columns(2)
    with chart_column:
        st.write("Confusion matrix")
        figure, axis = plt.subplots()
        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions, ax=axis, xticks_rotation="vertical", colorbar=False
        )
        figure.tight_layout()
        st.pyplot(figure)
        plt.close(figure)

    if hasattr(pipeline, "predict_proba"):
        class_labels = pipeline.named_steps["model"].classes_
        probabilities = pipeline.predict_proba(X_test)
        roc_figure, roc_axis = plt.subplots()
        curves_drawn = 0
        for index, class_label in enumerate(class_labels):
            binary_target = (y_test == class_label).astype(int)
            if binary_target.nunique() < 2:
                continue
            false_positive_rate, true_positive_rate, _ = roc_curve(
                binary_target, probabilities[:, index]
            )
            roc_axis.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{class_label} (AUC = {auc(false_positive_rate, true_positive_rate):.3f})",
            )
            curves_drawn += 1
        if curves_drawn:
            roc_axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
            roc_axis.set(
                xlabel="False positive rate",
                ylabel="True positive rate",
                title="One-vs-rest ROC curve",
            )
            roc_axis.legend(loc="lower right")
            roc_figure.tight_layout()
            with roc_column:
                st.write("ROC curve")
                st.pyplot(roc_figure)
        else:
            with roc_column:
                st.info("ROC curves require at least two classes in the test set.")
        plt.close(roc_figure)
else:
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    score_columns = st.columns(3)
    score_columns[0].metric("Mean absolute error", f"{mean_absolute_error(y_test, predictions):.3f}")
    score_columns[1].metric("Root mean squared error", f"{rmse:.3f}")
    score_columns[2].metric("R²", f"{r2_score(y_test, predictions):.3f}")

    figure, axis = plt.subplots()
    axis.scatter(y_test, predictions, alpha=0.7)
    lower = min(float(y_test.min()), float(np.min(predictions)))
    upper = max(float(y_test.max()), float(np.max(predictions)))
    axis.plot([lower, upper], [lower, upper], linestyle="--", color="gray")
    axis.set(
        xlabel="Actual values",
        ylabel="Predicted values",
        title="Actual vs. predicted",
    )
    figure.tight_layout()
    st.pyplot(figure)
    plt.close(figure)

results = X_test.copy()
results.insert(0, "actual", y_test)
results["predicted"] = predictions
st.subheader("Predictions")
st.dataframe(results, use_container_width=True)
st.download_button(
    "Download test predictions as CSV",
    data=results.to_csv(index=False).encode("utf-8"),
    file_name="test_predictions.csv",
    mime="text/csv",
)
