"""
app.py
======
Customer Churn Prediction System - Interactive Streamlit Web Application.

Features:
- Cohesive Dark Slate & Clean Light Theme (backed by .streamlit/config.toml)
- Pure-CSS KPI Grid & Inline Animated SVG Radial Churn Gauge (zero iframe clipping)
- Above-the-Fold Split Predictor Workspace with 3-Tab Compact Input Panel
- Smart Cascading Inputs + Strict Logical Validation (validate_customer_inputs)
- Log-Odds Waterfall & Interactive Sigmoid Curve Explorer
- Real-Time "What-If" Retention Simulator & Exact Counterfactual Path Finder
- Historical Cohort Twins & Printable HTML Customer Risk Dossier Export
- Side-by-Side Customer A vs. B Battle Mode, Batch CSV Scoring & Model Lab ROI
"""

import json
import sys
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

# -----------------------------------------------------------------------------
# Path Resolution
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
for _p in (str(PROJECT_ROOT), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from app.analytics_engine import (
        FEATURE_COLUMNS,
        PRESETS,
        RAW_DATA_PATH,
        X_TEST_RAW_PATH,
        Y_TEST_PATH,
        classify_risk_tier,
        clean_telco_dataframe,
        compute_full_prediction_breakdown,
        compute_roc_pr_data,
        compute_roi_curve,
        compute_threshold_metrics,
        explain_customer_prediction,
        find_counterfactual_paths,
        find_historical_twins,
        get_global_feature_weights,
        score_batch_dataframe,
        validate_customer_inputs,
    )
    from app.charts import (
        chart_ab_comparison,
        chart_confusion_matrix,
        chart_eda_churn_rate_by_cat,
        chart_eda_correlation,
        chart_eda_distribution,
        chart_global_coefficients,
        chart_log_odds_waterfall,
        chart_pr_curve,
        chart_roc_curve,
        chart_roi_curve,
        chart_sigmoid_explorer,
        chart_what_if_comparison,
    )
    from app.styles import (
        build_global_css,
        generate_risk_dossier_html,
        get_theme_tokens,
        render_hero_banner,
        render_inline_gauge_html,
        render_kpi_grid_html,
        render_metric_card_html,
    )
except ModuleNotFoundError:
    from analytics_engine import (
        FEATURE_COLUMNS,
        PRESETS,
        RAW_DATA_PATH,
        X_TEST_RAW_PATH,
        Y_TEST_PATH,
        classify_risk_tier,
        clean_telco_dataframe,
        compute_full_prediction_breakdown,
        compute_roc_pr_data,
        compute_roi_curve,
        compute_threshold_metrics,
        explain_customer_prediction,
        find_counterfactual_paths,
        find_historical_twins,
        get_global_feature_weights,
        score_batch_dataframe,
        validate_customer_inputs,
    )
    from charts import (
        chart_ab_comparison,
        chart_confusion_matrix,
        chart_eda_churn_rate_by_cat,
        chart_eda_correlation,
        chart_eda_distribution,
        chart_global_coefficients,
        chart_log_odds_waterfall,
        chart_pr_curve,
        chart_roc_curve,
        chart_roi_curve,
        chart_sigmoid_explorer,
        chart_what_if_comparison,
    )
    from styles import (
        build_global_css,
        generate_risk_dossier_html,
        get_theme_tokens,
        render_hero_banner,
        render_inline_gauge_html,
        render_kpi_grid_html,
        render_metric_card_html,
    )

PIPELINE_PATH = PROJECT_ROOT / "models" / "churn_pipeline.joblib"
CONFIG_PATH = PROJECT_ROOT / "models" / "model_config.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"


# -----------------------------------------------------------------------------
# Dynamic Configuration & Pipeline Loaders (Preserved for tests/test_app_logic.py)
# -----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model_configuration() -> Dict:
    """Loads model configuration and validated threshold from models/model_config.json."""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"selected_threshold": 0.57, "default_threshold": 0.50}


@st.cache_resource(show_spinner=False)
def load_churn_pipeline():
    """Loads the trained deployment pipeline artifact."""
    if not PIPELINE_PATH.exists():
        return None
    try:
        return joblib.load(PIPELINE_PATH)
    except Exception as e:
        st.error(f"Error loading pipeline: {e}")
        return None


@st.cache_data(show_spinner=False)
def load_cleaned_telco_data() -> pd.DataFrame:
    """Loads and cleans the 7,043-row historical Telco dataset."""
    raw = pd.read_csv(RAW_DATA_PATH)
    return clean_telco_dataframe(raw)


@st.cache_data(show_spinner=False)
def load_transformed_cohort(_pipeline, raw_df: pd.DataFrame) -> np.ndarray:
    """Caches preprocessor transform of historical cohort for fast twin matching."""
    preprocessor = _pipeline.named_steps["preprocessor"]
    return preprocessor.transform(raw_df[FEATURE_COLUMNS]).values


@st.cache_data(show_spinner=False)
def load_test_evaluation_bundle(_pipeline):
    """Loads held-out X_test_raw, y_test, and model predicted probabilities."""
    X_test_raw = pd.read_csv(X_TEST_RAW_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0].values.astype(int)
    y_prob = _pipeline.predict_proba(X_test_raw)[:, 1]
    return X_test_raw, y_test, y_prob


# -----------------------------------------------------------------------------
# UI Helper: Compact Tabbed Smart Cascading Customer Profile Editor
# -----------------------------------------------------------------------------
def render_customer_editor(prefix: str, defaults: Dict) -> Dict:
    """
    Renders a clean 3-tab customer editor with automatic cascading service rules
    (InternetService='No' locks add-ons; PhoneService='No' locks MultipleLines; tenure=0 locks TotalCharges=0).
    """
    tab_acct, tab_svc, tab_demo = st.tabs(["1. Contract & Billing", "2. Services & Add-ons", "3. Demographics"])

    with tab_acct:
        a1, a2 = st.columns(2)
        with a1:
            tenure = st.slider(
                "Tenure (Months)",
                0,
                72,
                int(defaults["tenure"]),
                key=f"{prefix}_tenure",
                help="Months customer has subscribed.",
            )
            contract = st.selectbox(
                "Contract Type",
                ["Month-to-month", "One year", "Two year"],
                index=["Month-to-month", "One year", "Two year"].index(defaults["Contract"]),
                key=f"{prefix}_contract",
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                18.0,
                125.0,
                float(defaults["MonthlyCharges"]),
                step=0.5,
                key=f"{prefix}_monthly",
            )
        with a2:
            payment = st.selectbox(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(defaults["PaymentMethod"]),
                key=f"{prefix}_pay",
            )
            billing = st.selectbox(
                "Paperless Billing",
                ["No", "Yes"],
                index=["No", "Yes"].index(defaults["PaperlessBilling"]),
                key=f"{prefix}_bill",
            )
            if tenure == 0:
                total_charges = st.number_input(
                    "Total Charges ($)",
                    0.0,
                    9000.0,
                    0.0,
                    step=10.0,
                    disabled=True,
                    key=f"{prefix}_total_zero",
                )
            else:
                init_tot = (
                    float(defaults["TotalCharges"])
                    if float(defaults["TotalCharges"]) > 0
                    else round(monthly_charges * tenure, 2)
                )
                total_charges = st.number_input(
                    "Total Charges ($)",
                    0.0,
                    9000.0,
                    init_tot,
                    step=10.0,
                    key=f"{prefix}_total",
                )

    with tab_svc:
        s_top1, s_top2, s_top3 = st.columns(3)
        with s_top1:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
                index=["DSL", "Fiber optic", "No"].index(defaults["InternetService"]),
                key=f"{prefix}_net",
            )
        with s_top2:
            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"],
                index=["Yes", "No"].index(defaults["PhoneService"]),
                key=f"{prefix}_phone",
            )
        with s_top3:
            if phone == "No":
                multiple_lines = st.selectbox("Multiple Lines", ["No phone service"], disabled=True, key=f"{prefix}_ml_dis")
            else:
                ml_def = defaults["MultipleLines"] if defaults["MultipleLines"] != "No phone service" else "No"
                multiple_lines = st.selectbox(
                    "Multiple Lines",
                    ["No", "Yes"],
                    index=["No", "Yes"].index(ml_def),
                    key=f"{prefix}_ml",
                )

        ad1, ad2, ad3 = st.columns(3)
        if internet == "No":
            with ad1:
                sec = st.selectbox("Online Security", ["No internet service"], disabled=True, key=f"{prefix}_sec_dis")
                tech = st.selectbox("Tech Support", ["No internet service"], disabled=True, key=f"{prefix}_tech_dis")
            with ad2:
                backup = st.selectbox("Online Backup", ["No internet service"], disabled=True, key=f"{prefix}_bak_dis")
                tv = st.selectbox("Streaming TV", ["No internet service"], disabled=True, key=f"{prefix}_tv_dis")
            with ad3:
                device = st.selectbox("Device Protection", ["No internet service"], disabled=True, key=f"{prefix}_dev_dis")
                movies = st.selectbox("Streaming Movies", ["No internet service"], disabled=True, key=f"{prefix}_mov_dis")
        else:
            with ad1:
                sec = st.selectbox("Online Security", ["No", "Yes"], index=0 if defaults["OnlineSecurity"] != "Yes" else 1, key=f"{prefix}_sec")
                tech = st.selectbox("Tech Support", ["No", "Yes"], index=0 if defaults["TechSupport"] != "Yes" else 1, key=f"{prefix}_tech")
            with ad2:
                backup = st.selectbox("Online Backup", ["No", "Yes"], index=0 if defaults["OnlineBackup"] != "Yes" else 1, key=f"{prefix}_bak")
                tv = st.selectbox("Streaming TV", ["No", "Yes"], index=0 if defaults["StreamingTV"] != "Yes" else 1, key=f"{prefix}_tv")
            with ad3:
                device = st.selectbox("Device Protection", ["No", "Yes"], index=0 if defaults["DeviceProtection"] != "Yes" else 1, key=f"{prefix}_dev")
                movies = st.selectbox("Streaming Movies", ["No", "Yes"], index=0 if defaults["StreamingMovies"] != "Yes" else 1, key=f"{prefix}_mov")

    with tab_demo:
        d1, d2 = st.columns(2)
        with d1:
            gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(defaults["gender"]), key=f"{prefix}_gender")
            senior = st.selectbox("Senior Citizen", ["No", "Yes"], index=["No", "Yes"].index(defaults["SeniorCitizen"]), key=f"{prefix}_senior")
        with d2:
            partner = st.selectbox("Partner", ["No", "Yes"], index=["No", "Yes"].index(defaults["Partner"]), key=f"{prefix}_partner")
            dependents = st.selectbox("Dependents", ["No", "Yes"], index=["No", "Yes"].index(defaults["Dependents"]), key=f"{prefix}_dep")

    return {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": sec,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": billing,
        "PaymentMethod": payment,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }


# -----------------------------------------------------------------------------
# Main Application Entrypoint
# -----------------------------------------------------------------------------
def main():
    model_config = load_model_configuration()
    selected_threshold = float(model_config.get("selected_threshold", 0.57))
    default_threshold = float(model_config.get("default_threshold", 0.50))

    st.set_page_config(
        page_title="Customer Churn Intelligence Suite",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "light"
    if "live_threshold" not in st.session_state:
        st.session_state["live_threshold"] = selected_threshold
    if "active_profile" not in st.session_state:
        st.session_state["active_profile"] = PRESETS[
            "⚠️ High-Probability Profile (Fiber Optic, Month-to-Month, Low Tenure)"
        ].copy()
    if "last_preset" not in st.session_state:
        st.session_state["last_preset"] = "⚠️ High-Probability Profile (Fiber Optic, Month-to-Month, Low Tenure)"

    with st.sidebar:
        st.markdown("### ⚙️ Controls")
        dark_on = st.toggle(
            "Dark Slate Mode",
            value=(st.session_state["theme_mode"] == "dark"),
            key="sidebar_theme_toggle",
        )
        st.session_state["theme_mode"] = "dark" if dark_on else "light"
        theme_mode = st.session_state["theme_mode"]
        t = get_theme_tokens(theme_mode)

        st.markdown("---")
        live_tau = st.slider(
            "Decision Threshold (τ)",
            min_value=0.10,
            max_value=0.90,
            value=float(st.session_state["live_threshold"]),
            step=0.01,
            key="sidebar_threshold_slider",
            help="Adjust τ across the app to explore precision/recall tradeoffs and ROI.",
        )
        st.session_state["live_threshold"] = live_tau
        if abs(live_tau - selected_threshold) > 1e-6:
            if st.button("↩️ Reset to τ = 0.57", width="stretch", key="sidebar_reset_tau"):
                st.session_state["live_threshold"] = selected_threshold
                st.toast("Decision threshold restored to validated τ = 0.57", icon="✅")
                st.rerun()

        st.markdown("---")
        st.markdown("**Model Summary**")
        st.caption(
            f"Balanced Logistic Regression\n\n"
            f"• Active τ: `{live_tau:.2f}`\n"
            f"• CV-Selected τ: `{selected_threshold:.2f}`\n"
            f"• Default τ: `{default_threshold:.2f}`\n"
            f"• Test ROC-AUC: `0.8417` | PR-AUC: `0.6331`"
        )

    st.markdown(build_global_css(theme_mode), unsafe_allow_html=True)

    # Full-width clickable top navigation buttons (100% clickable area & theme-consistent)
    nav_options = [
        "📈 Dashboard",
        "🎯 Predictor",
        "🆚 A vs B",
        "📂 Batch CSV",
        "📊 Analytics",
        "🔬 Model Lab",
    ]
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "📈 Dashboard"

    nav_cols = st.columns(len(nav_options), gap="small")
    for idx, opt in enumerate(nav_options):
        with nav_cols[idx]:
            is_active = st.session_state["active_page"] == opt
            if st.button(
                opt,
                key=f"top_nav_btn_{idx}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    st.session_state["active_page"] = opt
                    st.rerun()
    page = st.session_state["active_page"]

    pipeline = load_churn_pipeline()
    active_tau = float(st.session_state["live_threshold"])

    # =========================================================================
    # PAGE 1: EXECUTIVE DASHBOARD
    # =========================================================================
    if page == "📈 Dashboard":
        st.html(
            render_hero_banner(
                "Customer Churn Intelligence System",
                "Real-time churn scoring, counterfactual retention planning, and cost-benefit threshold optimization",
                badge_text="Balanced Logistic Regression • Leak-Free Pipeline",
            )
        )

        kpis = [
            {"label": "Total Customers", "display": "7,043", "caption": "IBM Telco Cohort", "color": t["accent"]},
            {"label": "Overall Churn Rate", "display": "26.54%", "caption": "~3:1 Class Imbalance", "color": t["danger"]},
            {"label": "Retained Accounts", "display": "5,174", "caption": "73.46% Retained Base", "color": t["success"]},
            {"label": "Churned Monthly Rev", "display": "$139,131", "caption": "1,869 Lost Accounts", "color": t["warning"]},
        ]
        st.html(render_kpi_grid_html(kpis, theme_mode))

        col_left, col_right = st.columns([1.1, 1])
        with col_left:
            st.html(
                """<div class="glass-panel"><h4>🎯 Core Capabilities</h4><ul><li><strong>Live Churn Predictor</strong>: 19 validated customer attributes scaled via <code>StandardScaler</code> &amp; <code>OneHotEncoder(drop='first')</code>.</li><li><strong>Log-Odds &amp; Sigmoid Explorer</strong>: Inspect exact additive shifts (<em>w<sub>i</sub> &middot; x<sub>i</sub></em>) and locate the customer on the sigmoid curve.</li><li><strong>What-If &amp; Counterfactual Planner</strong>: Simulate retention discounts or contract upgrades and discover minimal paths below threshold.</li><li><strong>Cohort Twins &amp; Batch Triage</strong>: Compare against 7,043 historical customers or score CSV batches with revenue-at-risk metrics.</li></ul></div>"""
            )

            st.info(
                "**Probability & Calibration Note**: Logistic Regression maps log-odds $z = w^T x + b$ into $[0, 1]$ via "
                "$\\hat{p} = \\frac{1}{1 + e^{-z}}$. Empirical calibration (e.g., Brier score or Platt scaling) has not been "
                "independently evaluated; outputs represent relative model-estimated risk scores."
            )

        with col_right:
            st.html(
                """<div class="glass-panel"><h4>🔍 Key Historical Churn Associations</h4><ul><li><strong>Contract Type</strong>: Month-to-month contracts show <strong>42.71%</strong> churn vs. <strong>2.83%</strong> for Two-year contracts.</li><li><strong>Tenure Hazard</strong>: Churned median tenure is <strong>10 months</strong> (vs. 38 months for retained accounts).</li><li><strong>Internet Service</strong>: Fiber optic subscribers churn at <strong>41.89%</strong> vs. <strong>18.96%</strong> for DSL.</li><li><strong>Payment Method</strong>: Electronic check users churn at <strong>45.29%</strong> vs. <strong>~15–17%</strong> for auto-pay.</li></ul></div>"""
            )

            c_m1, c_m2 = st.columns(2)
            with c_m1:
                st.html(render_metric_card_html("Test ROC-AUC", "0.8417", "1,409 Held-Out Customers", t["accent"], 80))
            with c_m2:
                st.html(render_metric_card_html("Test F1 @ τ=0.57", "0.6227", "73.26% Recall • 54.15% Prec", t["success"], 140))

    # =========================================================================
    # PAGE 2: PREDICTOR, WHAT-IF SIMULATOR, COUNTERFACTUALS & TWINS
    # =========================================================================
    elif page == "🎯 Predictor":
        st.html(
            render_hero_banner(
                "Customer Churn Predictor & Retention Lab",
                "Edit customer attributes on the left to inspect live churn probability, log-odds drivers, and retention plans",
                badge_text=f"Active Threshold τ = {active_tau:.2f}",
            )
        )

        if pipeline is None:
            st.error(f"❌ Model artifact not found at `{PIPELINE_PATH}`. Please run `python src/train.py` first.")
            st.stop()

        preset_choice = st.selectbox(
            "⚡ Quick Demonstration Presets",
            list(PRESETS.keys()),
            index=list(PRESETS.keys()).index(st.session_state["last_preset"])
            if st.session_state["last_preset"] in PRESETS
            else 0,
            key="pred_preset_select",
        )

        if preset_choice != st.session_state["last_preset"]:
            st.session_state["last_preset"] = preset_choice
            st.session_state["active_profile"] = PRESETS[preset_choice].copy()
            for k in list(st.session_state.keys()):
                if str(k).startswith("pred_") and k != "pred_preset_select":
                    del st.session_state[k]
            st.toast(f"Loaded preset: {preset_choice.split('(')[0].strip()}", icon="⚡")
            st.rerun()

        # Above-the-fold Split Workspace: Compact Inputs Left | Gauge + Decision Right
        col_inputs, col_result = st.columns([1.05, 1.15], gap="large")

        with col_inputs:
            st.markdown("##### 📝 Customer Profile (19 Attributes)")
            customer_dict = render_customer_editor("pred", st.session_state["active_profile"])
            st.session_state["active_profile"] = customer_dict

        validation_errors = validate_customer_inputs(customer_dict)
        if validation_errors:
            with col_result:
                st.error("⚠️ Input Validation Failed:")
                for err in validation_errors:
                    st.markdown(f"- {err}")
            st.stop()

        customer_df = pd.DataFrame([customer_dict])
        breakdown = compute_full_prediction_breakdown(pipeline, customer_df)
        churn_prob = breakdown["prob"]
        log_odds_z = breakdown["log_odds_z"]
        model_intercept = breakdown["intercept"]
        is_churn = bool(churn_prob >= active_tau)
        risk_tier, badge_css, tier_desc = classify_risk_tier(churn_prob, active_tau)

        with col_result:
            g_col, d_col = st.columns([1.0, 1.15], gap="medium")
            with g_col:
                st.html(render_inline_gauge_html(churn_prob, active_tau, theme_mode))
            with d_col:
                if is_churn:
                    st.html(
                        f'<div class="class-box-churn">'
                        f'<div style="font-size:0.74rem;font-weight:700;color:var(--danger);text-transform:uppercase;letter-spacing:0.06em;">Binary Decision (&tau; = {active_tau:.2f})</div>'
                        f'<div style="font-size:1.25rem;font-weight:800;color:var(--text-primary);margin:4px 0;">Class 1: Churn Risk</div>'
                        f'<div style="font-size:0.84rem;color:var(--text-secondary);"><strong>{churn_prob*100:.1f}%</strong> meets or exceeds <strong>{active_tau*100:.0f}%</strong> threshold.</div>'
                        f'</div>'
                    )
                else:
                    st.html(
                        f'<div class="class-box-retain">'
                        f'<div style="font-size:0.74rem;font-weight:700;color:var(--success);text-transform:uppercase;letter-spacing:0.06em;">Binary Decision (&tau; = {active_tau:.2f})</div>'
                        f'<div style="font-size:1.25rem;font-weight:800;color:var(--text-primary);margin:4px 0;">Class 0: Retained</div>'
                        f'<div style="font-size:0.84rem;color:var(--text-secondary);"><strong>{churn_prob*100:.1f}%</strong> is below <strong>{active_tau*100:.0f}%</strong> threshold.</div>'
                        f'</div>'
                    )

                st.html(
                    f'<div style="margin-bottom:8px;"><span class="{badge_css}">{risk_tier} Tier</span>'
                    f'<div style="font-size:0.8rem;color:var(--text-muted);margin-top:4px;">{tier_desc}</div></div>'
                )

                m_a, m_b = st.columns(2)
                with m_a:
                    st.metric("Log-Odds (z)", f"{log_odds_z:+.3f}", f"b = {model_intercept:+.3f}")
                with m_b:
                    st.metric("Annual Value", f"${customer_dict['MonthlyCharges']*12:,.0f}", customer_dict["Contract"])

        # Deep-Dive Analysis Tabs
        st.markdown("---")
        churn_drivers, retention_drivers, _ = explain_customer_prediction(pipeline, customer_df)
        counterfactuals_df = find_counterfactual_paths(pipeline, customer_dict, active_tau)
        raw_df = load_cleaned_telco_data()
        X_cohort_trans = load_transformed_cohort(pipeline, raw_df)
        twins_df, twins_summary = find_historical_twins(pipeline, raw_df, X_cohort_trans, customer_dict, k=5)

        tab_explain, tab_whatif, tab_cf, tab_twins, tab_export = st.tabs([
            "📊 Log-Odds & Sigmoid",
            "⚡ What-If Simulator",
            "🪄 Path to Retention",
            "🧬 Cohort Twins",
            "📄 Export Dossier",
        ])

        with tab_explain:
            c_wf, c_sig = st.columns(2)
            with c_wf:
                st.altair_chart(
                    chart_log_odds_waterfall(breakdown["active_contributions"], model_intercept, theme_mode),
                    width="stretch",
                )
            with c_sig:
                st.altair_chart(
                    chart_sigmoid_explorer(log_odds_z, churn_prob, active_tau, theme_mode),
                    width="stretch",
                )

            d1, d2 = st.columns(2)
            with d1:
                st.markdown("**🔺 Positive Churn Drivers (Log-Odds)**")
                if churn_drivers is not None and not churn_drivers.empty:
                    for _, row in churn_drivers.iterrows():
                        st.markdown(f"- `{row['ReadableName']}`: **+{row['Contribution']:.3f}** log-odds")
                else:
                    st.caption("No strong positive churn drivers (> +0.05).")
            with d2:
                st.markdown("**🟢 Protective Retention Drivers (Log-Odds)**")
                if retention_drivers is not None and not retention_drivers.empty:
                    for _, row in retention_drivers.iterrows():
                        st.markdown(f"- `{row['ReadableName']}`: **{row['Contribution']:.3f}** log-odds")
                else:
                    st.caption("No strong protective drivers (< -0.05).")

        with tab_whatif:
            st.markdown("#### ⚡ Real-Time Retention Intervention Simulator")
            st.caption("Adjust contract, payment method, add-ons, or monthly discount to preview probability reduction live.")

            w1, w2, w3, w4 = st.columns(4)
            with w1:
                sim_contract = st.selectbox(
                    "Simulated Contract",
                    ["Month-to-month", "One year", "Two year"],
                    index=["Month-to-month", "One year", "Two year"].index(customer_dict["Contract"]),
                    key="sim_contract",
                )
            with w2:
                sim_payment = st.selectbox(
                    "Simulated Payment",
                    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
                    index=["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"].index(customer_dict["PaymentMethod"]),
                    key="sim_payment",
                )
            with w3:
                sim_discount = st.slider("Monthly Discount ($/mo)", 0.0, 35.0, 0.0, step=1.0, key="sim_discount")
            with w4:
                sim_sec = st.checkbox(
                    "Add Online Security",
                    value=(customer_dict["OnlineSecurity"] == "Yes"),
                    disabled=(customer_dict["InternetService"] == "No"),
                    key="sim_sec",
                )
                sim_tech = st.checkbox(
                    "Add Tech Support",
                    value=(customer_dict["TechSupport"] == "Yes"),
                    disabled=(customer_dict["InternetService"] == "No"),
                    key="sim_tech",
                )

            sim_dict = customer_dict.copy()
            sim_dict["Contract"] = sim_contract
            sim_dict["PaymentMethod"] = sim_payment
            sim_dict["MonthlyCharges"] = max(18.0, round(customer_dict["MonthlyCharges"] - sim_discount, 2))
            if customer_dict["InternetService"] != "No":
                sim_dict["OnlineSecurity"] = "Yes" if sim_sec else "No"
                sim_dict["TechSupport"] = "Yes" if sim_tech else "No"

            sim_bd = compute_full_prediction_breakdown(pipeline, pd.DataFrame([sim_dict]))
            sim_prob = sim_bd["prob"]
            sim_z = sim_bd["log_odds_z"]
            delta_p = sim_prob - churn_prob

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                st.metric("Original Probability", f"{churn_prob*100:.1f}%")
            with sc2:
                st.metric("Simulated Probability", f"{sim_prob*100:.1f}%", f"{delta_p*100:+.1f}% pts", delta_color="inverse")
            with sc3:
                sim_status = "Retained (Class 0)" if sim_prob < active_tau else "Churn Risk (Class 1)"
                st.metric("Simulated Decision", sim_status, f"Δz = {sim_z - log_odds_z:+.3f}")

            cc1, cc2 = st.columns(2)
            with cc1:
                st.altair_chart(chart_what_if_comparison(churn_prob, sim_prob, active_tau, theme_mode), width="stretch")
            with cc2:
                st.altair_chart(
                    chart_sigmoid_explorer(log_odds_z, churn_prob, active_tau, theme_mode, sim_z, sim_prob),
                    width="stretch",
                )

        with tab_cf:
            st.markdown("#### 🪄 Counterfactual 'Path to Retention' Optimizer")
            st.caption("Ranks the minimal actionable interventions needed to drop this customer below threshold.")
            if counterfactuals_df.empty:
                st.success("✅ This customer is already at minimal churn risk — no further risk-reducing interventions needed.")
            else:
                for _, row in counterfactuals_df.head(6).iterrows():
                    flip_badge = (
                        f'<span class="tier-badge-low">{row["Outcome"]}</span>'
                        if row["Flips to Retained"]
                        else f'<span class="tier-badge-moderate">{row["Outcome"]}</span>'
                    )
                    st.html(
                        f'<div class="cf-card"><div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">'
                        f'<div><strong style="font-size:0.98rem;">{row["Action Plan"]}</strong><br>'
                        f'<span style="font-size:0.83rem;color:var(--text-muted);">New Churn Probability: <strong>{row["New Probability"]*100:.1f}%</strong> '
                        f'(<span style="color:var(--success);font-weight:700;">{row["Delta Prob"]*100:+.1f}% pts</span>) &bull; Effort Score: {row["Effort"]}</span></div>'
                        f'<div>{flip_badge}</div></div></div>'
                    )

        with tab_twins:
            st.markdown("#### 🧬 Historical Cohort Twins (5 Nearest Neighbors)")
            st.caption("Matched in standardized + one-hot feature space against all 7,043 historical customers.")
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                st.metric("Historical Twins Churned", f"{twins_summary['churned_count']} / {twins_summary['total']}")
            with tc2:
                st.metric("Cohort Twin Churn Rate", f"{twins_summary['churn_rate']*100:.0f}%")
            with tc3:
                st.metric("Top Match Similarity", f"{twins_df['Similarity %'].iloc[0]:.1f}%")
            st.dataframe(
                twins_df,
                width="stretch",
                column_config={
                    "Similarity %": st.column_config.ProgressColumn("Similarity %", min_value=0, max_value=100, format="%.1f%%"),
                    "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                    "TotalCharges": st.column_config.NumberColumn("Total ($)", format="$%.2f"),
                },
            )

        with tab_export:
            st.markdown("#### 📄 Printable Executive Risk Dossier")
            st.caption("Download a self-contained HTML report with profile attributes, probability score, drivers, counterfactuals, and cohort twins.")
            dossier_html = generate_risk_dossier_html(
                customer_dict=customer_dict,
                prob=churn_prob,
                is_churn=is_churn,
                threshold=active_tau,
                risk_tier=risk_tier,
                log_odds_z=log_odds_z,
                intercept=model_intercept,
                churn_drivers=churn_drivers,
                retention_drivers=retention_drivers,
                counterfactuals_df=counterfactuals_df,
                twins_summary=twins_summary,
            )
            st.download_button(
                label="⬇️ Download Printable Risk Dossier (.html)",
                data=dossier_html,
                file_name="customer_churn_risk_dossier.html",
                mime="text/html",
                type="primary",
            )

        st.html(
            '<div class="disclaimer-box"><strong>Methodological Notes:</strong> Probabilities are sigmoid outputs without independent empirical calibration; '
            'feature contributions reflect linear log-odds shifts (<em>w<sub>i</sub> &middot; x<sub>i</sub></em>) and historical observational associations rather than confirmed causal effects.</div>'
        )

    # =========================================================================
    # PAGE 3: CUSTOMER A VS. B BATTLE MODE
    # =========================================================================
    elif page == "🆚 A vs B":
        st.html(
            render_hero_banner(
                "Customer A vs. Customer B Battle Mode",
                "Compare two customer profiles side by side with dual animated gauges, spend exposure, and overlaid log-odds drivers",
                badge_text="Head-to-Head Diagnostics",
            )
        )
        if pipeline is None:
            st.error("Model artifact missing.")
            st.stop()

        preset_names = list(PRESETS.keys())
        col_a, col_b = st.columns(2, gap="large")
        with col_a:
            st.markdown("#### 🅰️ Customer A")
            pa = st.selectbox("Load Preset for A", preset_names, index=0, key="battle_pa")
            prof_a = render_customer_editor("battle_a", PRESETS[pa])
        with col_b:
            st.markdown("#### 🅱️ Customer B")
            pb = st.selectbox("Load Preset for B", preset_names, index=2, key="battle_pb")
            prof_b = render_customer_editor("battle_b", PRESETS[pb])

        err_a = validate_customer_inputs(prof_a)
        err_b = validate_customer_inputs(prof_b)
        if err_a or err_b:
            for e in err_a:
                st.error(f"Customer A: {e}")
            for e in err_b:
                st.error(f"Customer B: {e}")
            st.stop()

        bd_a = compute_full_prediction_breakdown(pipeline, pd.DataFrame([prof_a]))
        bd_b = compute_full_prediction_breakdown(pipeline, pd.DataFrame([prof_b]))

        st.markdown("---")
        g1, g_mid, g2 = st.columns([1, 0.75, 1], gap="medium")
        with g1:
            st.html(render_inline_gauge_html(bd_a["prob"], active_tau, theme_mode, "Customer A Churn Risk"))
        with g_mid:
            diff_p = (bd_a["prob"] - bd_b["prob"]) * 100
            st.metric("Risk Gap (A - B)", f"{diff_p:+.1f}% pts")
            st.metric("Monthly Spend A vs B", f"${prof_a['MonthlyCharges']:.0f} vs ${prof_b['MonthlyCharges']:.0f}")
            st.metric("Log-Odds Δ (A - B)", f"{bd_a['log_odds_z'] - bd_b['log_odds_z']:+.3f}")
        with g2:
            st.html(render_inline_gauge_html(bd_b["prob"], active_tau, theme_mode, "Customer B Churn Risk"))

        st.altair_chart(
            chart_ab_comparison(bd_a["active_contributions"], bd_b["active_contributions"], "Customer A", "Customer B", theme_mode),
            width="stretch",
        )

    # =========================================================================
    # PAGE 4: BATCH CSV UPLOAD & TRIAGE CENTER
    # =========================================================================
    elif page == "📂 Batch CSV":
        st.html(
            render_hero_banner(
                "Batch CSV Scoring & Revenue Triage Center",
                "Score customer cohorts in bulk, filter risk tiers, inspect validation flags, and export prioritized retention lists",
                badge_text=f"Bulk Inference • Threshold τ = {active_tau:.2f}",
            )
        )
        if pipeline is None:
            st.error("Model artifact missing.")
            st.stop()

        c_up, c_demo = st.columns([2, 1])
        with c_up:
            uploaded = st.file_uploader("Upload Customer CSV (19 features or raw Telco format)", type=["csv"])
        with c_demo:
            use_demo_batch = st.button("⚡ Load 100 Held-Out Test Customers Demo", width="stretch", type="primary")
            sample_template = pd.read_csv(X_TEST_RAW_PATH).head(10).to_csv(index=False)
            st.download_button("⬇️ Download CSV Template (10 rows)", sample_template, "sample_customers_template.csv", "text/csv", width="stretch")

        if use_demo_batch:
            st.session_state["batch_df"] = pd.read_csv(X_TEST_RAW_PATH).head(100)
            st.toast("Loaded 100 held-out customers for batch scoring!", icon="📂")

        batch_input_df = None
        if uploaded is not None:
            batch_input_df = pd.read_csv(uploaded)
        elif "batch_df" in st.session_state:
            batch_input_df = st.session_state["batch_df"]

        if batch_input_df is not None:
            try:
                scored_df, summary = score_batch_dataframe(pipeline, batch_input_df, active_tau)
            except Exception as e:
                st.error(f"Could not score CSV: {e}")
                st.stop()

            kpis = [
                {"label": "Customers Scored", "display": f"{summary['total_customers']:,}", "caption": f"{summary['invalid_rows']} validation flags", "color": t["accent"]},
                {"label": "High Risk Flagged", "display": f"{summary['high_risk_count']:,}", "caption": f"{summary['predicted_churn_rate']*100:.1f}% flagged rate", "color": t["danger"]},
                {"label": "Moderate Risk Tier", "display": f"{summary['moderate_risk_count']:,}", "caption": "35% to threshold", "color": t["warning"]},
                {"label": "Monthly Rev at Risk", "display": f"${summary['monthly_rev_at_risk']:,.0f}", "caption": f"of ${summary['total_monthly_rev']:,.0f}/mo total", "color": t["danger"]},
            ]
            st.html(render_kpi_grid_html(kpis, theme_mode))

            tier_filter = st.multiselect(
                "Filter Scored Table by Risk Tier",
                ["High Risk", "Moderate Risk", "Low Risk"],
                default=["High Risk", "Moderate Risk", "Low Risk"],
            )
            filtered = scored_df[scored_df["Risk_Tier"].isin(tier_filter)].sort_values("Churn_Probability_%", ascending=False)

            st.dataframe(
                filtered,
                width="stretch",
                height=380,
                column_config={
                    "Churn_Probability_%": st.column_config.ProgressColumn(
                        "Churn Prob %", min_value=0, max_value=100, format="%.1f%%"
                    ),
                    "MonthlyCharges": st.column_config.NumberColumn("Monthly ($)", format="$%.2f"),
                    "TotalCharges": st.column_config.NumberColumn("Total ($)", format="$%.2f"),
                },
            )

            st.download_button(
                "⬇️ Export Scored Retention List (.csv)",
                filtered.to_csv(index=False),
                "scored_churn_triage.csv",
                "text/csv",
                type="primary",
            )
        else:
            st.info("Upload a CSV above or click **Load 100 Held-Out Test Customers Demo** to preview bulk scoring.")

    # =========================================================================
    # PAGE 5: INTERACTIVE ANALYTICS (EDA)
    # =========================================================================
    elif page == "📊 Analytics":
        st.html(
            render_hero_banner(
                "Interactive Exploratory Data Analysis",
                "Filter the 7,043-customer IBM Telco cohort live and inspect churn associations with interactive Altair charts",
                badge_text="Live Observational Cohort Explorer",
            )
        )

        df_eda = load_cleaned_telco_data()
        f1, f2 = st.columns(2)
        with f1:
            sel_contracts = st.multiselect("Filter Contract Types", sorted(df_eda["Contract"].unique()), default=sorted(df_eda["Contract"].unique()))
        with f2:
            sel_nets = st.multiselect("Filter Internet Service", sorted(df_eda["InternetService"].unique()), default=sorted(df_eda["InternetService"].unique()))

        filtered_eda = df_eda[df_eda["Contract"].isin(sel_contracts) & df_eda["InternetService"].isin(sel_nets)]
        if filtered_eda.empty:
            st.warning("No records match the selected filters.")
            st.stop()

        obs_churn = float((filtered_eda["Churn"] == "Yes").mean())
        st.caption(f"Showing **{len(filtered_eda):,}** customers | Filtered Empirical Churn Rate: **{obs_churn*100:.2f}%**")

        tab1, tab2, tab3, tab4 = st.tabs(["Contracts & Services", "Tenure & Charges", "Correlations", "Static Report Figures"])
        with tab1:
            c1, c2 = st.columns(2)
            with c1:
                st.altair_chart(chart_eda_churn_rate_by_cat(filtered_eda, "Contract", "Churn Rate by Contract Type", theme_mode), width="stretch")
            with c2:
                st.altair_chart(chart_eda_churn_rate_by_cat(filtered_eda, "InternetService", "Churn Rate by Internet Service", theme_mode), width="stretch")
            st.altair_chart(chart_eda_churn_rate_by_cat(filtered_eda, "PaymentMethod", "Churn Rate by Payment Method", theme_mode), width="stretch")

        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                st.altair_chart(chart_eda_distribution(filtered_eda, "tenure", "Tenure Distribution by Churn", 4, theme_mode), width="stretch")
            with c2:
                st.altair_chart(chart_eda_distribution(filtered_eda, "MonthlyCharges", "Monthly Charges Distribution by Churn", 5, theme_mode), width="stretch")

        with tab3:
            st.altair_chart(chart_eda_correlation(filtered_eda, theme_mode), width="stretch")

        with tab4:
            st.caption("Archived high-resolution Matplotlib figures generated during Phase 3 & Phase 4 (`reports/figures/`).")
            fig_files = sorted(FIGURES_DIR.glob("*.png")) if FIGURES_DIR.exists() else []
            if fig_files:
                chosen_fig = st.selectbox("Select Saved Figure", [f.name for f in fig_files])
                st.image(Image.open(FIGURES_DIR / chosen_fig), width="stretch")

    # =========================================================================
    # PAGE 6: MODEL LAB & BUSINESS ROI SIMULATOR
    # =========================================================================
    elif page == "🔬 Model Lab":
        st.html(
            render_hero_banner(
                "Model Performance Lab & Business ROI Simulator",
                "Evaluate live threshold tradeoffs across 1,409 held-out test customers and optimize expected retention savings",
                badge_text=f"Live Operating Point τ = {active_tau:.2f}",
            )
        )
        if pipeline is None:
            st.error("Model artifact missing.")
            st.stop()

        _, y_test, y_prob = load_test_evaluation_bundle(pipeline)
        metrics = compute_threshold_metrics(y_test, y_prob, active_tau)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        with m1:
            st.metric("Accuracy", f"{metrics['accuracy']*100:.2f}%", f"τ = {active_tau:.2f}")
        with m2:
            st.metric("Precision", f"{metrics['precision']*100:.2f}%", f"FP = {metrics['fp']}")
        with m3:
            st.metric("Recall", f"{metrics['recall']*100:.2f}%", f"FN = {metrics['fn']}")
        with m4:
            st.metric("F1-Score", f"{metrics['f1']:.4f}", f"TP = {metrics['tp']}")
        with m5:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.4f}", "Threshold-free")
        with m6:
            st.metric("PR-AUC", f"{metrics['pr_auc']:.4f}", "Baseline 26.54%")

        roc_df, pr_df = compute_roc_pr_data(y_test, y_prob)
        current_fpr = metrics["fp"] / max(metrics["fp"] + metrics["tn"], 1)

        t_perf, t_roi, t_weights = st.tabs(["Confusion Matrix & Curves", "💰 Business ROI Calculator", "⚖️ Global Weights & Odds Ratios"])

        with t_perf:
            c1, c2, c3 = st.columns(3)
            with c1:
                st.altair_chart(chart_confusion_matrix(metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"], theme_mode), width="stretch")
            with c2:
                st.altair_chart(chart_roc_curve(roc_df, current_fpr, metrics["recall"], metrics["roc_auc"], theme_mode), width="stretch")
            with c3:
                st.altair_chart(chart_pr_curve(pr_df, metrics["recall"], metrics["precision"], metrics["pr_auc"], theme_mode), width="stretch")

        with t_roi:
            st.markdown("#### 💰 Retention Campaign Cost-Benefit Optimizer")
            r1, r2, r3 = st.columns(3)
            with r1:
                ltv = st.number_input("Customer Lifetime Value (LTV $)", 200.0, 5000.0, 1200.0, step=50.0)
            with r2:
                offer_cost = st.number_input("Retention Offer Cost ($ / targeted)", 5.0, 300.0, 45.0, step=5.0)
            with r3:
                accept_rate = st.slider("Offer Save / Acceptance Rate", 0.10, 0.90, 0.40, step=0.05)

            roi_df = compute_roi_curve(y_test, y_prob, ltv, offer_cost, accept_rate)
            best_row = roi_df.loc[roi_df["Net_Expected_Savings"].idxmax()]
            active_row = roi_df.iloc[(roi_df["Threshold"] - active_tau).abs().argsort()[:1]].iloc[0]

            rc1, rc2, rc3 = st.columns(3)
            with rc1:
                st.metric("Net Savings @ Active τ", f"${active_row['Net_Expected_Savings']:,.0f}", f"Targets {int(active_row['Targeted_Customers'])} customers")
            with rc2:
                st.metric("Optimal ROI Threshold", f"τ = {best_row['Threshold']:.2f}", f"Max Net Savings ${best_row['Net_Expected_Savings']:,.0f}")
            with rc3:
                st.metric("Optimal F1 @ Max ROI", f"{best_row['F1_Score']:.4f}", f"Reaches {int(best_row['TP'])} churners")

            st.altair_chart(chart_roi_curve(roi_df, active_tau, theme_mode), width="stretch")

        with t_weights:
            weights_df = get_global_feature_weights(pipeline)
            cw1, cw2 = st.columns([1.2, 1])
            with cw1:
                st.altair_chart(chart_global_coefficients(weights_df, theme_mode), width="stretch")
            with cw2:
                st.dataframe(
                    weights_df,
                    width="stretch",
                    height=420,
                    column_config={
                        "Coefficient (Log-Odds)": st.column_config.NumberColumn(format="%+.4f"),
                        "Odds Ratio (exp(w))": st.column_config.NumberColumn(format="%.3f"),
                    },
                )

    st.markdown("---")
    st.caption("Customer Churn Intelligence Suite | Python, Scikit-Learn, Altair & Streamlit")


if __name__ == "__main__":
    main()
