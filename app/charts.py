"""
charts.py
=========
Interactive Altair/Vega-Lite visualizations for EDA, Log-Odds Waterfall,
Interactive Sigmoid Curve Explorer, What-If Simulator, A/B Battle,
and Live Threshold / Business ROI evaluation.
"""

from typing import Optional
import altair as alt
import numpy as np
import pandas as pd

try:
    from app.styles import get_theme_tokens
except ModuleNotFoundError:
    from styles import get_theme_tokens


def _style_chart(chart: alt.Chart, theme_mode: str = "dark", height: int = 320) -> alt.Chart:
    """Applies unified Dark/Light transparent theme styling to an Altair chart."""
    t = get_theme_tokens(theme_mode)
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(
            labelColor=t["text_secondary"],
            titleColor=t["text_primary"],
            gridColor=t["grid_line"],
            gridOpacity=0.45,
            domainColor=t["grid_line"],
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=t["text_secondary"],
            titleColor=t["text_primary"],
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_title(
            color=t["text_primary"],
            fontSize=14,
            fontWeight="bold",
            anchor="start",
        )
    )


def chart_log_odds_waterfall(active_df: pd.DataFrame, intercept: float, theme_mode: str = "dark") -> alt.Chart:
    """
    Renders a diverging horizontal bar chart of active feature contributions (w_i * x_i)
    plus the baseline intercept b, sorted by magnitude.
    """
    t = get_theme_tokens(theme_mode)
    top_df = active_df.head(12)[["ReadableName", "Contribution"]].copy()
    intercept_row = pd.DataFrame([{"ReadableName": "Baseline Intercept (b)", "Contribution": intercept}])
    plot_df = pd.concat([intercept_row, top_df], ignore_index=True)
    plot_df["Impact"] = np.where(
        plot_df["ReadableName"] == "Baseline Intercept (b)",
        "Baseline Intercept",
        np.where(plot_df["Contribution"] >= 0, "Increases Churn Odds", "Decreases Churn Odds"),
    )
    plot_df["AbsVal"] = plot_df["Contribution"].abs()

    bars = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=4, height=18)
        .encode(
            x=alt.X("Contribution:Q", title="Log-Odds Shift (wᵢ · xᵢ)"),
            y=alt.Y("ReadableName:N", sort="-x", title=None),
            color=alt.Color(
                "Impact:N",
                scale=alt.Scale(
                    domain=["Increases Churn Odds", "Decreases Churn Odds", "Baseline Intercept"],
                    range=[t["danger"], t["success"], t["accent"]],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("ReadableName:N", title="Feature"),
                alt.Tooltip("Contribution:Q", title="Log-Odds Shift", format="+.4f"),
                alt.Tooltip("Impact:N", title="Direction"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(
        strokeDash=[4, 4], color=t["text_muted"], strokeWidth=1.2
    ).encode(x="x:Q")

    return _style_chart((bars + zero_rule).properties(title="Log-Odds Contribution Breakdown (Top Active Drivers)"), theme_mode, height=340)


def chart_sigmoid_explorer(
    z_val: float,
    prob_val: float,
    threshold: float = 0.57,
    theme_mode: str = "dark",
    compare_z: Optional[float] = None,
    compare_prob: Optional[float] = None,
) -> alt.Chart:
    """
    Plots the exact logistic sigmoid curve p = 1 / (1 + e^-z) across [-6, 6],
    shading the Churn Risk region (p >= tau) and highlighting the customer's exact (z, p).
    """
    t = get_theme_tokens(theme_mode)
    z_min = min(-6.0, float(z_val) - 0.8, (float(compare_z) - 0.8) if compare_z is not None else -6.0)
    z_max = max(6.0, float(z_val) + 0.8, (float(compare_z) + 0.8) if compare_z is not None else 6.0)
    z_grid = np.linspace(z_min, z_max, 220)
    p_grid = 1.0 / (1.0 + np.exp(-z_grid))

    curve_df = pd.DataFrame({
        "z": z_grid,
        "p": p_grid,
        "Threshold": threshold,
        "Zone": np.where(p_grid >= threshold, "Churn Risk Zone (p ≥ τ)", "Retained Zone (p < τ)"),
    })

    tau_z = float(np.log(threshold / max(1.0 - threshold, 1e-6)))

    area_risk = (
        alt.Chart(curve_df[curve_df["p"] >= threshold])
        .mark_area(opacity=0.18, color=t["danger"])
        .encode(x="z:Q", y="p:Q", y2=alt.value(0))
    )

    sigmoid_line = (
        alt.Chart(curve_df)
        .mark_line(strokeWidth=3, color=t["accent"])
        .encode(
            x=alt.X("z:Q", title="Total Linear Log-Odds (z = wᵀx + b)"),
            y=alt.Y("p:Q", title="Estimated Churn Probability (p̂)", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            tooltip=[
                alt.Tooltip("z:Q", title="Log-Odds (z)", format="+.2f"),
                alt.Tooltip("p:Q", title="Probability", format=".1%"),
            ],
        )
    )

    tau_rule_h = alt.Chart(pd.DataFrame({"y": [threshold]})).mark_rule(
        strokeDash=[5, 4], color=t["warning"], strokeWidth=1.8
    ).encode(y="y:Q")

    tau_rule_v = alt.Chart(pd.DataFrame({"x": [tau_z]})).mark_rule(
        strokeDash=[5, 4], color=t["warning"], strokeWidth=1.4
    ).encode(x="x:Q")

    points_data = [{
        "z": float(z_val),
        "p": float(prob_val),
        "Label": "Current Customer",
    }]
    if compare_z is not None and compare_prob is not None:
        points_data.append({
            "z": float(compare_z),
            "p": float(compare_prob),
            "Label": "Simulated (What-If)",
        })
    pts_df = pd.DataFrame(points_data)

    customer_halo = (
        alt.Chart(pts_df)
        .mark_point(size=360, filled=True, opacity=0.28)
        .encode(
            x="z:Q",
            y="p:Q",
            color=alt.Color(
                "Label:N",
                scale=alt.Scale(
                    domain=["Current Customer", "Simulated (What-If)"],
                    range=[t["danger"] if prob_val >= threshold else t["success"], t["accent"]],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
        )
    )

    customer_dot = (
        alt.Chart(pts_df)
        .mark_point(size=120, filled=True, stroke="white", strokeWidth=2)
        .encode(
            x="z:Q",
            y="p:Q",
            color=alt.Color(
                "Label:N",
                scale=alt.Scale(
                    domain=["Current Customer", "Simulated (What-If)"],
                    range=[t["danger"] if prob_val >= threshold else t["success"], t["accent"]],
                ),
            ),
            tooltip=[
                alt.Tooltip("Label:N", title="Profile"),
                alt.Tooltip("z:Q", title="Log-Odds (z)", format="+.3f"),
                alt.Tooltip("p:Q", title="Probability", format=".1%"),
            ],
        )
    )

    layers = area_risk + sigmoid_line + tau_rule_h + tau_rule_v + customer_halo + customer_dot
    return _style_chart(
        layers.properties(title=f"Interactive Sigmoid Curve Explorer (Threshold τ = {threshold:.2f} at z* = {tau_z:+.2f})"),
        theme_mode,
        height=310,
    )


def chart_what_if_comparison(before_prob: float, after_prob: float, threshold: float, theme_mode: str = "dark") -> alt.Chart:
    """Side-by-side horizontal Before vs. After probability bar with threshold marker."""
    t = get_theme_tokens(theme_mode)
    df = pd.DataFrame([
        {"Scenario": "1. Original Profile", "Probability": before_prob, "Status": "Above Threshold" if before_prob >= threshold else "Below Threshold"},
        {"Scenario": "2. Simulated Intervention", "Probability": after_prob, "Status": "Above Threshold" if after_prob >= threshold else "Below Threshold"},
    ])
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=6, height=32)
        .encode(
            x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Estimated Churn Probability"),
            y=alt.Y("Scenario:N", title=None),
            color=alt.Color(
                "Status:N",
                scale=alt.Scale(domain=["Above Threshold", "Below Threshold"], range=[t["danger"], t["success"]]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Scenario:N"),
                alt.Tooltip("Probability:Q", format=".1%"),
                alt.Tooltip("Status:N"),
            ],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [threshold]})).mark_rule(strokeDash=[5, 4], color=t["warning"], strokeWidth=2).encode(x="x:Q")
    return _style_chart((bars + rule).properties(title="Before vs. After Retention Simulation"), theme_mode, height=180)


def chart_ab_comparison(
    contrib_a: pd.DataFrame,
    contrib_b: pd.DataFrame,
    name_a: str = "Customer A",
    name_b: str = "Customer B",
    theme_mode: str = "dark",
) -> alt.Chart:
    """Grouped bar chart comparing top log-odds feature contributions for Customer A vs. Customer B."""
    t = get_theme_tokens(theme_mode)
    a_sub = contrib_a[["ReadableName", "Contribution"]].copy()
    a_sub["Profile"] = name_a
    b_sub = contrib_b[["ReadableName", "Contribution"]].copy()
    b_sub["Profile"] = name_b

    merged = pd.concat([a_sub, b_sub], ignore_index=True)
    top_feats = (
        merged.groupby("ReadableName")["Contribution"]
        .apply(lambda s: s.abs().max())
        .sort_values(ascending=False)
        .head(10)
        .index.tolist()
    )
    plot_df = merged[merged["ReadableName"].isin(top_feats)]

    chart = (
        alt.Chart(plot_df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("Contribution:Q", title="Log-Odds Contribution (wᵢ · xᵢ)"),
            y=alt.Y("ReadableName:N", title=None, sort=top_feats),
            yOffset="Profile:N",
            color=alt.Color(
                "Profile:N",
                scale=alt.Scale(domain=[name_a, name_b], range=[t["accent"], "#A78BFA"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Profile:N"),
                alt.Tooltip("ReadableName:N", title="Feature"),
                alt.Tooltip("Contribution:Q", format="+.4f"),
            ],
        )
    )
    return _style_chart(chart.properties(title="Side-by-Side Log-Odds Driver Comparison"), theme_mode, height=340)


def chart_eda_churn_rate_by_cat(df: pd.DataFrame, col: str, title: str, theme_mode: str = "dark") -> alt.Chart:
    """Interactive stacked count + churn rate summary bar chart for a categorical column."""
    t = get_theme_tokens(theme_mode)
    summary = (
        df.groupby(col, as_index=False)
        .agg(
            Total=("Churn", "count"),
            Churned=("Churn", lambda s: int((s == "Yes").sum())),
        )
    )
    summary["ChurnRate"] = summary["Churned"] / summary["Total"]
    summary["Retained"] = summary["Total"] - summary["Churned"]

    bars = (
        alt.Chart(summary)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X(f"{col}:N", title=col, sort="-y"),
            y=alt.Y("ChurnRate:Q", title="Observed Churn Rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.55])),
            color=alt.Color("ChurnRate:Q", scale=alt.Scale(range=[t["success"], t["warning"], t["danger"]]), legend=None),
            tooltip=[
                alt.Tooltip(f"{col}:N", title=col),
                alt.Tooltip("Total:Q", title="Total Customers", format=","),
                alt.Tooltip("Churned:Q", title="Churned", format=","),
                alt.Tooltip("Retained:Q", title="Retained", format=","),
                alt.Tooltip("ChurnRate:Q", title="Churn Rate", format=".2%"),
            ],
        )
    )
    text = (
        alt.Chart(summary)
        .mark_text(dy=-8, fontSize=11, fontWeight="bold", color=t["text_primary"])
        .encode(
            x=alt.X(f"{col}:N", sort="-y"),
            y="ChurnRate:Q",
            text=alt.Text("ChurnRate:Q", format=".1%"),
        )
    )
    return _style_chart((bars + text).properties(title=title), theme_mode, height=290)


def chart_eda_distribution(df: pd.DataFrame, col: str, title: str, bin_step: int, theme_mode: str = "dark") -> alt.Chart:
    """Interactive grouped histogram comparing Churned vs. Retained distribution (pre-binned in Python)."""
    t = get_theme_tokens(theme_mode)
    col_min = float(df[col].min())
    col_max = float(df[col].max())
    start = int(np.floor(col_min / bin_step) * bin_step)
    end = int(np.ceil((col_max + 1e-6) / bin_step) * bin_step) + bin_step
    edges = np.arange(start, max(end, start + bin_step), bin_step)

    rows = []
    for churn_val in ["No", "Yes"]:
        sub = df.loc[df["Churn"] == churn_val, col].dropna().values
        counts, _ = np.histogram(sub, bins=edges)
        for i, count in enumerate(counts):
            rows.append({
                "BinStart": float(edges[i]),
                "BinEnd": float(edges[i + 1]),
                "Range": f"{edges[i]:g}–{edges[i+1]:g}",
                "Count": int(count),
                "Churn": churn_val,
            })
    binned_df = pd.DataFrame(rows)

    chart = (
        alt.Chart(binned_df)
        .mark_bar(opacity=0.68)
        .encode(
            x=alt.X("BinStart:Q", title=col),
            x2="BinEnd:Q",
            y=alt.Y("Count:Q", stack=None, title="Customer Count"),
            color=alt.Color(
                "Churn:N",
                scale=alt.Scale(domain=["No", "Yes"], range=[t["success"], t["danger"]]),
                legend=alt.Legend(orient="top", title="Historical Churn"),
            ),
            tooltip=[
                alt.Tooltip("Range:N", title=f"{col} Range"),
                alt.Tooltip("Churn:N", title="Churned"),
                alt.Tooltip("Count:Q", title="Customers", format=","),
            ],
        )
    )
    return _style_chart(chart.properties(title=title), theme_mode, height=290)


def chart_eda_correlation(df: pd.DataFrame, theme_mode: str = "dark") -> alt.Chart:
    """Interactive correlation matrix heatmap for numerical features + binary Churn."""
    t = get_theme_tokens(theme_mode)
    num_df = df[["tenure", "MonthlyCharges", "TotalCharges"]].copy()
    num_df["Churn (Binary)"] = (df["Churn"] == "Yes").astype(int)
    corr = num_df.corr().reset_index().melt(id_vars="index")
    corr.columns = ["Var1", "Var2", "Correlation"]

    base = alt.Chart(corr).encode(
        x=alt.X("Var1:N", title=None),
        y=alt.Y("Var2:N", title=None),
    )
    rect = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color("Correlation:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
        tooltip=[
            alt.Tooltip("Var1:N"),
            alt.Tooltip("Var2:N"),
            alt.Tooltip("Correlation:Q", format="+.3f"),
        ],
    )
    text = base.mark_text(fontSize=12, fontWeight="bold").encode(
        text=alt.Text("Correlation:Q", format=".2f"),
        color=alt.condition("abs(datum.Correlation) > 0.45", alt.value("white"), alt.value(t["text_primary"])),
    )
    return _style_chart((rect + text).properties(title="Numerical Feature Correlation Matrix"), theme_mode, height=290)


def chart_confusion_matrix(tn: int, fp: int, fn: int, tp: int, theme_mode: str = "dark") -> alt.Chart:
    """Interactive 2x2 Confusion Matrix heatmap updating dynamically with threshold tau."""
    t = get_theme_tokens(theme_mode)
    cm_df = pd.DataFrame([
        {"Actual": "Actual: Retained (0)", "Predicted": "Pred: Retained (0)", "Count": tn, "Label": f"TN: {tn}"},
        {"Actual": "Actual: Retained (0)", "Predicted": "Pred: Churn (1)", "Count": fp, "Label": f"FP: {fp}"},
        {"Actual": "Actual: Churn (1)", "Predicted": "Pred: Retained (0)", "Count": fn, "Label": f"FN: {fn}"},
        {"Actual": "Actual: Churn (1)", "Predicted": "Pred: Churn (1)", "Count": tp, "Label": f"TP: {tp}"},
    ])
    base = alt.Chart(cm_df).encode(
        x=alt.X("Predicted:N", title=None),
        y=alt.Y("Actual:N", title=None),
    )
    rect = base.mark_rect(cornerRadius=8).encode(
        color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues"), legend=None),
        tooltip=["Actual:N", "Predicted:N", alt.Tooltip("Count:Q", format=",")],
    )
    txt = base.mark_text(fontSize=16, fontWeight="bold").encode(
        text="Label:N",
        color=alt.condition("datum.Count > 450", alt.value("white"), alt.value(t["text_primary"])),
    )
    return _style_chart((rect + txt).properties(title="Live Confusion Matrix (1,409 Test Customers)"), theme_mode, height=270)


def chart_roc_curve(roc_df: pd.DataFrame, current_fpr: float, current_tpr: float, roc_auc: float, theme_mode: str = "dark") -> alt.Chart:
    """Interactive ROC curve with live operating point for the selected threshold tau."""
    t = get_theme_tokens(theme_mode)
    line = (
        alt.Chart(roc_df)
        .mark_line(strokeWidth=3, color=t["accent"])
        .encode(
            x=alt.X("FPR:Q", title="False Positive Rate (1 - Specificity)"),
            y=alt.Y("TPR:Q", title="True Positive Rate (Recall)"),
            tooltip=[
                alt.Tooltip("Threshold:Q", format=".2f"),
                alt.Tooltip("TPR:Q", title="Recall", format=".3f"),
                alt.Tooltip("FPR:Q", title="FPR", format=".3f"),
            ],
        )
    )
    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[5, 5], color=t["text_muted"]).encode(x="x:Q", y="y:Q")
    pt = (
        alt.Chart(pd.DataFrame([{"FPR": current_fpr, "TPR": current_tpr}]))
        .mark_point(size=150, filled=True, color=t["danger"], stroke="white", strokeWidth=2)
        .encode(x="FPR:Q", y="TPR:Q", tooltip=[alt.Tooltip("FPR:Q", format=".3f"), alt.Tooltip("TPR:Q", format=".3f")])
    )
    return _style_chart((diag + line + pt).properties(title=f"Interactive ROC Curve (AUC = {roc_auc:.4f})"), theme_mode, height=290)


def chart_pr_curve(pr_df: pd.DataFrame, current_rec: float, current_prec: float, pr_auc: float, theme_mode: str = "dark") -> alt.Chart:
    """Interactive Precision-Recall curve with live operating point for the selected threshold tau."""
    t = get_theme_tokens(theme_mode)
    line = (
        alt.Chart(pr_df)
        .mark_line(strokeWidth=3, color="#A78BFA")
        .encode(
            x=alt.X("Recall:Q", title="Recall (Sensitivity)"),
            y=alt.Y("Precision:Q", title="Precision", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("Threshold:Q", format=".2f"),
                alt.Tooltip("Precision:Q", format=".3f"),
                alt.Tooltip("Recall:Q", format=".3f"),
            ],
        )
    )
    pt = (
        alt.Chart(pd.DataFrame([{"Recall": current_rec, "Precision": current_prec}]))
        .mark_point(size=150, filled=True, color=t["danger"], stroke="white", strokeWidth=2)
        .encode(x="Recall:Q", y="Precision:Q", tooltip=[alt.Tooltip("Recall:Q", format=".3f"), alt.Tooltip("Precision:Q", format=".3f")])
    )
    return _style_chart((line + pt).properties(title=f"Interactive Precision-Recall Curve (PR-AUC = {pr_auc:.4f})"), theme_mode, height=290)


def chart_roi_curve(roi_df: pd.DataFrame, active_tau: float, theme_mode: str = "dark") -> alt.Chart:
    """Plots Net Expected Retention Savings ($) across decision thresholds."""
    t = get_theme_tokens(theme_mode)
    area = (
        alt.Chart(roi_df)
        .mark_area(opacity=0.22, color=t["success"])
        .encode(x="Threshold:Q", y="Net_Expected_Savings:Q")
    )
    line = (
        alt.Chart(roi_df)
        .mark_line(strokeWidth=3, color=t["success"])
        .encode(
            x=alt.X("Threshold:Q", title="Decision Threshold (τ)"),
            y=alt.Y("Net_Expected_Savings:Q", title="Net Expected Retention Savings ($)"),
            tooltip=[
                alt.Tooltip("Threshold:Q", format=".2f"),
                alt.Tooltip("Net_Expected_Savings:Q", title="Net Savings ($)", format="$,.0f"),
                alt.Tooltip("Targeted_Customers:Q", title="Targeted Customers"),
                alt.Tooltip("TP:Q", title="True Churners Reached"),
                alt.Tooltip("F1_Score:Q", title="F1-Score", format=".4f"),
            ],
        )
    )
    rule = alt.Chart(pd.DataFrame({"x": [active_tau]})).mark_rule(strokeDash=[5, 4], color=t["warning"], strokeWidth=2).encode(x="x:Q")
    return _style_chart((area + line + rule).properties(title="Business ROI Curve: Net Expected Savings vs. Threshold τ"), theme_mode, height=290)


def chart_global_coefficients(weights_df: pd.DataFrame, theme_mode: str = "dark") -> alt.Chart:
    """Interactive global model feature weights bar chart."""
    t = get_theme_tokens(theme_mode)
    top_df = weights_df.head(18).copy()
    bars = (
        alt.Chart(top_df)
        .mark_bar(cornerRadiusEnd=4)
        .encode(
            x=alt.X("Coefficient (Log-Odds):Q", title="Model Weight (Log-Odds)"),
            y=alt.Y("Feature:N", sort="-x", title=None),
            color=alt.Color(
                "Direction:N",
                scale=alt.Scale(domain=["Increases Churn Odds", "Decreases Churn Odds"], range=[t["danger"], t["success"]]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Feature:N"),
                alt.Tooltip("Coefficient (Log-Odds):Q", format="+.4f"),
                alt.Tooltip("Odds Ratio (exp(w)):Q", format=".3f"),
            ],
        )
    )
    return _style_chart(bars.properties(title="Top 18 Global Logistic Regression Weights"), theme_mode, height=420)
