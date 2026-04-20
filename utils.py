import io
import json
import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

from lime.lime_tabular import LimeTabularExplainer
from fpdf import FPDF

MODEL_DIR = "models"


def load_artifacts():
    model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
    feature_path = os.path.join(MODEL_DIR, "feature_names.pkl")
    background_path = os.path.join(MODEL_DIR, "X_train_background.pkl")
    metrics_path = os.path.join(MODEL_DIR, "metrics.json")

    model = joblib.load(model_path)
    feature_names = joblib.load(feature_path)
    background = joblib.load(background_path)

    with open(metrics_path, "r") as f:
        metrics = json.load(f)

    return model, feature_names, background, metrics


def get_prediction(model, input_df):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    return int(pred), float(prob)


def get_risk_level(prob):
    if prob < 0.30:
        return "Low Risk"
    elif prob < 0.60:
        return "Moderate Risk"
    return "High Risk"


def get_feature_importance(model, feature_names):
    df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)
    return df


def get_shap_explanation(model, input_df):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_df)

    if isinstance(shap_values, list):
        values = shap_values[1][0]
    else:
        if len(shap_values.shape) == 3:
            values = shap_values[0, :, 1]
        elif len(shap_values.shape) == 2:
            values = shap_values[0]
        else:
            raise ValueError(f"Unexpected SHAP output shape: {shap_values.shape}")

    shap_df = pd.DataFrame({
        "Feature": list(input_df.columns),
        "SHAP Value": list(values)
    }).sort_values(by="SHAP Value", ascending=False)

    return shap_df


def create_shap_plot(shap_df):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    plot_df = shap_df.sort_values(by="SHAP Value", ascending=True)

    ax.barh(plot_df["Feature"], plot_df["SHAP Value"])
    ax.set_title("SHAP Explanation")
    ax.set_xlabel("Impact on Prediction")
    ax.set_ylabel("Features")
    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def get_lime_explanation(model, background_df, input_df):
    explainer = LimeTabularExplainer(
        training_data=background_df.values,
        feature_names=list(background_df.columns),
        class_names=["No Disease", "Disease"],
        mode="classification"
    )

    exp = explainer.explain_instance(
        data_row=input_df.iloc[0].values,
        predict_fn=model.predict_proba,
        num_features=min(8, input_df.shape[1])
    )

    return exp.as_list()


def get_top_factors(shap_df, top_n=3):
    positive = shap_df.sort_values(by="SHAP Value", ascending=False).head(top_n)
    negative = shap_df.sort_values(by="SHAP Value", ascending=True).head(top_n)
    return positive, negative


def get_recommendations(row, pred, prob, shap_df=None):
    tips = []

    # Risk-based main advice
    if pred == 1:
        if prob >= 0.75:
            tips.append("High predicted risk detected. Please consult a cardiologist as early as possible.")
        elif prob >= 0.50:
            tips.append("Moderate-to-high heart risk detected. A medical checkup is strongly recommended.")
        else:
            tips.append("Some signs of possible heart-related risk are present. Monitor your health regularly.")
    else:
        if prob < 0.30:
            tips.append("Current prediction suggests low heart disease risk. Maintain your healthy routine.")
        else:
            tips.append("Risk is currently lower, but some parameters should still be monitored regularly.")

    # Personalized recommendations based on patient values
    if row["age"] >= 60:
        tips.append("Because of age-related cardiovascular risk, regular heart screening is recommended.")

    if row["trestbps"] >= 140:
        tips.append("Resting blood pressure is high. Reduce salt intake, manage stress, and monitor blood pressure frequently.")
    elif row["trestbps"] < 90:
        tips.append("Resting blood pressure appears low. Discuss this with a doctor if dizziness or weakness is present.")

    if row["chol"] >= 240:
        tips.append("Cholesterol is high. Reduce oily and fried foods, and follow a heart-healthy diet.")
    elif row["chol"] >= 200:
        tips.append("Borderline cholesterol detected. Increase fiber intake and limit saturated fat.")

    if row["fbs"] == 1:
        tips.append("Fasting blood sugar is elevated. Monitor blood glucose and reduce excess sugar intake.")

    if row["thalach"] < 120:
        tips.append("Maximum heart rate is low. Ask a healthcare professional about improving cardiovascular fitness safely.")
    elif row["thalach"] > 180:
        tips.append("Very high maximum heart rate detected. Ensure exercise intensity is appropriate and medically safe.")

    if row["exang"] == 1:
        tips.append("Exercise-induced angina is present. Avoid overexertion and seek medical advice before intense physical activity.")

    if row["oldpeak"] >= 2.0:
        tips.append("Oldpeak is high, which may indicate cardiac stress. A proper clinical evaluation is advised.")
    elif row["oldpeak"] >= 1.0:
        tips.append("Mild ST depression detected. Periodic cardiac monitoring may be helpful.")

    if row["ca"] >= 2:
        tips.append("Multiple major vessels are involved. This may indicate higher cardiovascular concern and needs careful review.")

    if row["cp"] == 3:
        tips.append("Chest pain type suggests closer cardiac attention. Track symptoms and seek evaluation if pain continues.")
    elif row["cp"] == 0 and pred == 1:
        tips.append("Even without typical chest pain, the model found concerning patterns. Do not ignore other symptoms.")

    # SHAP-based personalized explanation advice
    if shap_df is not None and not shap_df.empty:
        top_risk_features = shap_df.sort_values(by="SHAP Value", ascending=False).head(3)["Feature"].tolist()

        if "chol" in top_risk_features:
            tips.append("Cholesterol appears to be one of the major contributors to this prediction. Dietary control is important.")
        if "trestbps" in top_risk_features:
            tips.append("Blood pressure is a major contributor to the risk score. Regular BP tracking is recommended.")
        if "oldpeak" in top_risk_features:
            tips.append("Oldpeak strongly influenced the prediction. This suggests the need for cardiac stress evaluation.")
        if "thalach" in top_risk_features:
            tips.append("Heart rate response was an important factor. Improving cardiovascular conditioning may help if advised medically.")
        if "exang" in top_risk_features:
            tips.append("Exercise-induced angina strongly affected the result. Avoid strenuous activity until medically reviewed.")
        if "ca" in top_risk_features:
            tips.append("Major vessel involvement contributed strongly to the result. A specialist opinion is advisable.")

    # General healthy lifestyle suggestion
    tips.append("Follow a balanced diet, maintain regular physical activity, avoid smoking, and attend periodic health checkups.")

    # Remove duplicates while preserving order
    final_tips = []
    seen = set()
    for tip in tips:
        if tip not in seen:
            final_tips.append(tip)
            seen.add(tip)

    return final_tips


def create_pdf_report(input_df, pred, prob, risk, top_factors, recommendations):
    from fpdf import FPDF

    def clean_text(text):
        # FPDF works best with latin-1 compatible text
        return str(text).replace("•", "-").replace("₹", "Rs").encode("latin-1", "replace").decode("latin-1")

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    page_width = pdf.w - 2 * pdf.l_margin

    # Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(page_width, 10, clean_text("Heart Disease Prediction Report"), ln=True)

    # Summary
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(page_width, 8, clean_text(f"Prediction: {'Heart Disease' if pred == 1 else 'No Heart Disease'}"), ln=True)
    pdf.cell(page_width, 8, clean_text(f"Probability: {prob:.2%}"), ln=True)
    pdf.cell(page_width, 8, clean_text(f"Risk Level: {risk}"), ln=True)
    pdf.ln(4)

    # Patient Input
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(page_width, 10, clean_text("Patient Input"), ln=True)

    pdf.set_font("Helvetica", "", 10)
    for col in input_df.columns:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(page_width, 7, clean_text(f"{col}: {input_df.iloc[0][col]}"))
    pdf.ln(2)

    # Top Risk Factors
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(page_width, 10, clean_text("Top Risk Factors"), ln=True)

    pdf.set_font("Helvetica", "", 10)
    for _, row in top_factors.iterrows():
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(page_width, 7, clean_text(f"{row['Feature']}: {row['SHAP Value']:.4f}"))
    pdf.ln(2)

    # Recommendations
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(page_width, 10, clean_text("Recommendations"), ln=True)

    pdf.set_font("Helvetica", "", 10)
    for rec in recommendations:
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(page_width, 7, clean_text(f"- {rec}"))
        pdf.ln(1)

    pdf.ln(3)

    # Disclaimer
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(
        page_width,
        6,
        clean_text(
            "Disclaimer: This project is for educational use only. "
            "It is not a substitute for professional medical diagnosis."
        )
    )

    output = pdf.output(dest="S")
    if isinstance(output, str):
        return output.encode("latin-1", "replace")
    return bytes(output)