import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils import (
    load_artifacts,
    get_prediction,
    get_risk_level,
    get_feature_importance,
    get_shap_explanation,
    create_shap_plot,
    get_lime_explanation,
    get_top_factors,
    get_recommendations,
    create_pdf_report
)

st.set_page_config(
    page_title="HeartAI - Heart Disease Prediction",
    page_icon="❤️",
    layout="wide"
)


def load_css():
    with open("assets/style.css", "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def metric_card(label, value):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def risk_box(risk, prob):
    css_class = "low-risk"
    if risk == "Moderate Risk":
        css_class = "medium-risk"
    elif risk == "High Risk":
        css_class = "high-risk"

    st.markdown(
        f"""
        <div class="risk-box {css_class}">
            {risk}<br>
            Probability: {prob:.2%}
        </div>
        """,
        unsafe_allow_html=True
    )


def create_gauge(prob):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%"},
        title={"text": "Risk Probability"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#1E293B"},
            "steps": [
                {"range": [0, 30], "color": "#22C55E"},
                {"range": [30, 60], "color": "#FACC15"},
                {"range": [60, 100], "color": "#EF4444"},
            ],
        }
    ))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    return fig


def show_home():
    st.markdown('<div class="hero-card">', unsafe_allow_html=True)
    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown('<div class="main-title">AI Powered Heart Disease Prediction</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sub-title">Predict heart disease risk using Random Forest and Explainable AI. '
            'Get clear, visual and understandable healthcare insights.</div>',
            unsafe_allow_html=True
        )
        st.info("Use the sidebar to go to Prediction, XAI Insights, Analytics, and Report pages.")

    with col2:
        st.image(
            "https://images.unsplash.com/photo-1579684385127-1ef15d508118?q=80&w=1200&auto=format&fit=crop",
            use_container_width=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("Model", "Random Forest")
    with c2:
        metric_card("Explainability", "SHAP + LIME")
    with c3:
        metric_card("Website", "Modern Dashboard")


def show_prediction_page(model):
    st.markdown('<div class="main-title">Heart Disease Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter patient details below.</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 20, 100, 55)
        sex = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x == 0 else "Male")
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        trestbps = st.slider("Resting Blood Pressure", 80, 220, 130)
        chol = st.slider("Cholesterol", 100, 600, 240)
        fbs = st.selectbox("Fasting Blood Sugar", [0, 1])

    with col2:
        restecg = st.selectbox("Rest ECG", [0, 1, 2])
        thalach = st.slider("Maximum Heart Rate", 60, 220, 150)
        exang = st.selectbox("Exercise Induced Angina", [0, 1])
        oldpeak = st.slider("Oldpeak", 0.0, 6.5, 1.0, 0.1)
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Major Vessels", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thal", [0, 1, 2, 3])

    input_df = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal
    }])

    if st.button("Predict Heart Disease Risk"):
        pred, prob = get_prediction(model, input_df)
        risk = get_risk_level(prob)

        st.session_state["input_df"] = input_df
        st.session_state["pred"] = pred
        st.session_state["prob"] = prob
        st.session_state["risk"] = risk

    if "pred" in st.session_state:
        pred = st.session_state["pred"]
        prob = st.session_state["prob"]
        risk = st.session_state["risk"]
        input_df = st.session_state["input_df"]

        st.write("")
        risk_box(risk, prob)

        c1, c2 = st.columns(2)

        with c1:
            st.plotly_chart(create_gauge(prob), use_container_width=True)

        with c2:
            st.markdown("### Patient Summary")
            st.dataframe(input_df, use_container_width=True)

        if pred == 1:
            st.error("Prediction: Heart Disease Detected")
        else:
            st.success("Prediction: No Heart Disease Detected")

        st.markdown("### Health Recommendations")
        shap_df = get_shap_explanation(model, input_df)
        recs = get_recommendations(input_df.iloc[0], pred, prob, shap_df)
        for rec in recs:
            st.write(f"- {rec}")


def show_xai_page(model, feature_names, background):
    st.markdown('<div class="main-title">Explainable AI Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">See why the model made this prediction.</div>', unsafe_allow_html=True)

    if "input_df" not in st.session_state:
        st.warning("Please make a prediction first.")
        return

    input_df = st.session_state["input_df"]

    importance_df = get_feature_importance(model, feature_names)
    shap_df = get_shap_explanation(model, input_df)
    positive, negative = get_top_factors(shap_df)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Global Feature Importance")
        fig = px.bar(
            importance_df.head(10).sort_values(by="Importance"),
            x="Importance",
            y="Feature",
            orientation="h"
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### SHAP Explanation")
        shap_img = create_shap_plot(shap_df)
        st.image(shap_img, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Top Risk Increasing Factors")
        st.dataframe(positive, use_container_width=True)

    with c2:
        st.markdown("### Top Risk Reducing Factors")
        st.dataframe(negative, use_container_width=True)

    st.markdown("### LIME Explanation")
    lime_list = get_lime_explanation(model, background, input_df)
    lime_df = pd.DataFrame(lime_list, columns=["Rule", "Weight"])
    st.dataframe(lime_df, use_container_width=True)


def show_analytics_page(metrics):
    st.markdown('<div class="main-title">Model Analytics</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Performance metrics of the trained Random Forest model.</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        metric_card("Accuracy", f"{metrics['accuracy']:.2%}")
    with c2:
        metric_card("Precision", f"{metrics['precision']:.2%}")
    with c3:
        metric_card("Recall", f"{metrics['recall']:.2%}")
    with c4:
        metric_card("F1 Score", f"{metrics['f1_score']:.2%}")
    with c5:
        metric_card("ROC-AUC", f"{metrics['roc_auc']:.2%}")

    st.write("")
    st.markdown("### Confusion Matrix")

    cm = metrics["confusion_matrix"]
    cm_df = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"])

    fig = px.imshow(cm_df, text_auto=True, aspect="auto")
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Best Parameters")
    st.json(metrics["best_params"])


def show_report_page(model):
    st.markdown('<div class="main-title">Prediction Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Download the current prediction as PDF.</div>', unsafe_allow_html=True)

    if "input_df" not in st.session_state:
        st.warning("Please make a prediction first.")
        return

    input_df = st.session_state["input_df"]
    pred = st.session_state["pred"]
    prob = st.session_state["prob"]
    risk = st.session_state["risk"]

    shap_df = get_shap_explanation(model, input_df)
    positive, _ = get_top_factors(shap_df)
    recs = get_recommendations(input_df.iloc[0], pred, prob, shap_df)

    pdf_bytes = create_pdf_report(input_df, pred, prob, risk, positive, recs)

    st.markdown("### Report Preview")
    st.dataframe(input_df, use_container_width=True)
    st.write(f"Prediction: {'Heart Disease' if pred == 1 else 'No Heart Disease'}")
    st.write(f"Probability: {prob:.2%}")
    st.write(f"Risk Level: {risk}")

    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name="heart_disease_report.pdf",
        mime="application/pdf"
    )


def main():
    load_css()
    model, feature_names, background, metrics = load_artifacts()

    st.sidebar.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=70)
    st.sidebar.title("HeartAI")

    page = st.sidebar.radio(
        "Navigation",
        ["Home", "Prediction", "XAI Insights", "Analytics", "Report"]
    )

    if page == "Home":
        show_home()
    elif page == "Prediction":
        show_prediction_page(model)
    elif page == "XAI Insights":
        show_xai_page(model, feature_names, background)
    elif page == "Analytics":
        show_analytics_page(metrics)
    elif page == "Report":
        show_report_page(model)

    st.sidebar.markdown("---")
    st.sidebar.caption("Educational project only. Not a medical diagnosis system.")


if __name__ == "__main__":
    main()