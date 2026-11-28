"""
styles.py
=========
Cohesive Light Executive & Dark Slate theme tokens, full Streamlit element styling,
purposeful CSS keyframe animations, inline SVG radial gauge (zero Markdown parsing),
pure-CSS responsive KPI strip, and standalone HTML Risk Dossier generator.
"""

from html import escape
import math
from typing import Dict, List, Optional
import pandas as pd


def get_theme_tokens(theme_mode: str = "light") -> Dict[str, str]:
    """Returns cohesive color tokens for Clean Light Executive or Dark Slate theme."""
    if theme_mode == "dark":
        return {
            "mode": "dark",
            "bg_app": "#0B1120",
            "bg_sidebar": "#111827",
            "bg_card": "#162033",
            "bg_card_solid": "#162033",
            "bg_subtle": "#1E293B",
            "bg_input": "#1E293B",
            "border_card": "rgba(148, 163, 184, 0.20)",
            "border_strong": "rgba(148, 163, 184, 0.34)",
            "text_primary": "#F8FAFC",
            "text_secondary": "#CBD5E1",
            "text_muted": "#94A3B8",
            "accent": "#38BDF8",
            "accent_hover": "#0EA5E9",
            "accent_soft": "rgba(56, 189, 248, 0.16)",
            "danger": "#F87171",
            "danger_bg": "rgba(127, 29, 29, 0.32)",
            "danger_border": "rgba(248, 113, 113, 0.45)",
            "warning": "#FBBF24",
            "warning_bg": "rgba(120, 53, 15, 0.32)",
            "warning_border": "rgba(251, 191, 36, 0.45)",
            "success": "#34D399",
            "success_bg": "rgba(6, 78, 59, 0.32)",
            "success_border": "rgba(52, 211, 153, 0.45)",
            "shadow": "0 4px 18px rgba(0, 0, 0, 0.28)",
            "grid_line": "#293548",
            "gauge_track": "#293548",
        }
    return {
        "mode": "light",
        "bg_app": "#F8FAFC",
        "bg_sidebar": "#FFFFFF",
        "bg_card": "#FFFFFF",
        "bg_card_solid": "#FFFFFF",
        "bg_subtle": "#F1F5F9",
        "bg_input": "#FFFFFF",
        "border_card": "#E2E8F0",
        "border_strong": "#CBD5E1",
        "text_primary": "#0F172A",
        "text_secondary": "#334155",
        "text_muted": "#64748B",
        "accent": "#2563EB",
        "accent_hover": "#1D4ED8",
        "accent_soft": "#EFF6FF",
        "danger": "#DC2626",
        "danger_bg": "#FEF2F2",
        "danger_border": "#FECACA",
        "warning": "#D97706",
        "warning_bg": "#FFFBEB",
        "warning_border": "#FDE68A",
        "success": "#059669",
        "success_bg": "#ECFDF5",
        "success_border": "#A7F3D0",
        "shadow": "0 1px 3px rgba(15, 23, 42, 0.05), 0 6px 16px rgba(15, 23, 42, 0.04)",
        "grid_line": "#E2E8F0",
        "gauge_track": "#E2E8F0",
    }


def build_global_css(theme_mode: str = "light") -> str:
    """
    Builds global CSS (zero leading indentation) overriding Streamlit surfaces,
    inline code pills, alerts, segmented controls, inputs, and custom cards.
    """
    t = get_theme_tokens(theme_mode)
    active_nav_text = "#0F172A" if theme_mode == "dark" else "#FFFFFF"
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

:root {{
    --bg-app: {t['bg_app']};
    --bg-sidebar: {t['bg_sidebar']};
    --bg-card: {t['bg_card']};
    --bg-subtle: {t['bg_subtle']};
    --border-card: {t['border_card']};
    --border-strong: {t['border_strong']};
    --text-primary: {t['text_primary']};
    --text-secondary: {t['text_secondary']};
    --text-muted: {t['text_muted']};
    --accent: {t['accent']};
    --accent-soft: {t['accent_soft']};
    --danger: {t['danger']};
    --danger-bg: {t['danger_bg']};
    --danger-border: {t['danger_border']};
    --warning: {t['warning']};
    --warning-bg: {t['warning_bg']};
    --success: {t['success']};
    --success-bg: {t['success_bg']};
    --success-border: {t['success_border']};
    --card-shadow: {t['shadow']};
}}

html, body, .stApp, [data-testid="stAppViewContainer"] {{
    background-color: {t['bg_app']} !important;
    color: {t['text_primary']} !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}}

[data-testid="stHeader"] {{
    background: transparent !important;
}}
[data-testid="stHeader"] button,
[data-testid="stHeader"] span,
[data-testid="stHeader"] svg {{
    color: {t['text_secondary']} !important;
    fill: {t['text_secondary']} !important;
}}

[data-testid="stMainBlockContainer"],
.block-container {{
    padding-top: 3.4rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1320px !important;
}}

/* Sidebar */
[data-testid="stSidebar"],
[data-testid="stSidebar"] > div:first-child {{
    background-color: {t['bg_sidebar']} !important;
    border-right: 1px solid {t['border_card']} !important;
}}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {{
    color: {t['text_primary']} !important;
}}

/* Typography & Inline Code */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {{
    color: {t['text_primary']} !important;
}}

[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p {{
    color: {t['text_muted']} !important;
}}

code,
[data-testid="stMarkdownContainer"] code {{
    background-color: {t['bg_subtle']} !important;
    color: {t['accent']} !important;
    border: 1px solid {t['border_card']} !important;
    padding: 1px 6px !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.84em !important;
}}

/* Alerts (st.info / st.success / st.error / st.warning) */
[data-testid="stAlert"] {{
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border_strong']} !important;
    border-left: 4px solid {t['accent']} !important;
    border-radius: 12px !important;
    box-shadow: {t['shadow']} !important;
}}
[data-testid="stAlert"] p,
[data-testid="stAlert"] strong,
[data-testid="stAlert"] li,
[data-testid="stAlert"] div {{
    color: {t['text_primary']} !important;
}}

/* Inputs, Selectboxes, Multiselects & Dropdown Popovers */
[data-testid="stAppViewContainer"] [data-baseweb="select"] > div,
[data-testid="stAppViewContainer"] [data-baseweb="select"] > div > div,
[data-testid="stAppViewContainer"] [data-baseweb="input"] > div,
[data-testid="stAppViewContainer"] [data-testid="stNumberInputContainer"],
[data-testid="stAppViewContainer"] [data-testid="stNumberInputContainer"] > div {{
    background: {t['bg_input']} !important;
    background-color: {t['bg_input']} !important;
    border-color: {t['border_strong']} !important;
    color: {t['text_primary']} !important;
    border-radius: 10px !important;
}}
[data-testid="stAppViewContainer"] [data-baseweb="select"] span,
[data-testid="stAppViewContainer"] [data-baseweb="select"] input,
[data-testid="stAppViewContainer"] [data-baseweb="select"] svg,
[data-testid="stAppViewContainer"] [data-baseweb="input"] input,
[data-testid="stAppViewContainer"] [data-testid="stNumberInputContainer"] input {{
    color: {t['text_primary']} !important;
    fill: {t['text_secondary']} !important;
}}
[data-testid="stAppViewContainer"] [data-testid="stNumberInputContainer"] button {{
    background: {t['bg_subtle']} !important;
    background-color: {t['bg_subtle']} !important;
    color: {t['text_primary']} !important;
    border-color: {t['border_card']} !important;
}}

/* Dropdown Popover Menus */
[data-baseweb="popover"],
[data-baseweb="popover"] > div,
[data-baseweb="menu"],
ul[role="listbox"],
[role="listbox"] {{
    background: {t['bg_card']} !important;
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border_strong']} !important;
    color: {t['text_primary']} !important;
}}
[role="option"],
ul[role="listbox"] li {{
    background: transparent !important;
    color: {t['text_primary']} !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"],
ul[role="listbox"] li:hover {{
    background: {t['bg_subtle']} !important;
    color: {t['text_primary']} !important;
}}

/* Primary & Secondary Buttons, Download Buttons, File Uploader & Expanders */
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"],
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondaryFormSubmit"],
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[kind="secondary"],
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button[kind="secondary"] {{
    background: {t['bg_card']} !important;
    background-color: {t['bg_card']} !important;
    color: {t['text_primary']} !important;
    border: 1px solid {t['border_strong']} !important;
    border-radius: 10px !important;
    min-height: 42px !important;
    font-weight: 600 !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, transform 0.12s ease !important;
}}
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"] *,
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondaryFormSubmit"] *,
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[kind="secondary"] *,
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button[kind="secondary"] * {{
    color: {t['text_primary']} !important;
}}
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[kind="secondary"]:hover,
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button[kind="secondary"]:hover {{
    background: {t['bg_subtle']} !important;
    background-color: {t['bg_subtle']} !important;
    border-color: {t['accent']} !important;
    transform: translateY(-1px);
}}
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-primary"],
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[kind="primary"],
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button[kind="primary"] {{
    background: {t['accent']} !important;
    background-color: {t['accent']} !important;
    color: {active_nav_text} !important;
    border: 1px solid {t['accent']} !important;
    border-radius: 10px !important;
    min-height: 42px !important;
    font-weight: 700 !important;
}}
[data-testid="stAppViewContainer"] button[data-testid="stBaseButton-primary"] *,
[data-testid="stAppViewContainer"] [data-testid="stButton"] button[kind="primary"] *,
[data-testid="stAppViewContainer"] [data-testid="stDownloadButton"] button[kind="primary"] * {{
    color: {active_nav_text} !important;
}}
[data-testid="stFileUploaderDropzone"] {{
    background-color: {t['bg_card']} !important;
    border: 1px dashed {t['border_strong']} !important;
    color: {t['text_primary']} !important;
}}
[data-testid="stFileUploaderDropzone"] * {{
    color: {t['text_secondary']} !important;
}}
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] summary {{
    background-color: {t['bg_card']} !important;
    border-color: {t['border_card']} !important;
    color: {t['text_primary']} !important;
}}

/* Segmented Control Top Navigation (covers stSegmentedControl, stButtonGroup, and stBaseButton-segmented_control*) */
[data-testid="stSegmentedControl"],
[data-testid="stButtonGroup"] {{
    background-color: {t['bg_card']} !important;
    border: 1px solid {t['border_card']} !important;
    border-radius: 12px !important;
    padding: 4px !important;
    margin-bottom: 10px !important;
    box-shadow: {t['shadow']} !important;
}}
[data-testid="stSegmentedControl"] > div,
[data-testid="stButtonGroup"] > div {{
    background-color: transparent !important;
    gap: 4px !important;
}}
button[data-testid="stBaseButton-segmented_control"],
[data-testid="stButtonGroup"] button,
[data-testid="stSegmentedControl"] button {{
    background-color: transparent !important;
    color: {t['text_secondary']} !important;
    border: 1px solid transparent !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    transition: background-color 0.16s ease, color 0.16s ease !important;
}}
button[data-testid="stBaseButton-segmented_control"] p,
button[data-testid="stBaseButton-segmented_control"] span,
[data-testid="stButtonGroup"] button p,
[data-testid="stButtonGroup"] button span {{
    color: {t['text_secondary']} !important;
}}
button[data-testid="stBaseButton-segmented_control"]:hover,
[data-testid="stButtonGroup"] button:hover {{
    background-color: {t['bg_subtle']} !important;
    color: {t['text_primary']} !important;
}}
button[data-testid="stBaseButton-segmented_control"]:hover p,
[data-testid="stButtonGroup"] button:hover p {{
    color: {t['text_primary']} !important;
}}
button[data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[data-selected="true"],
[data-testid="stSegmentedControl"] button[aria-checked="true"],
[data-testid="stSegmentedControl"] button[data-selected="true"] {{
    background-color: {t['accent']} !important;
    color: {active_nav_text} !important;
    border-color: {t['accent']} !important;
}}
button[data-testid="stBaseButton-segmented_controlActive"] *,
[data-testid="stButtonGroup"] button[aria-checked="true"] *,
[data-testid="stButtonGroup"] button[data-selected="true"] *,
[data-testid="stSegmentedControl"] button[aria-checked="true"] *,
[data-testid="stSegmentedControl"] button[data-selected="true"] * {{
    color: {active_nav_text} !important;
}}

/* Tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
    gap: 6px;
    border-bottom: 1px solid {t['border_card']} !important;
}}
[data-testid="stTabs"] button[role="tab"] {{
    color: {t['text_muted']} !important;
    font-weight: 600 !important;
    padding: 8px 14px !important;
    border-radius: 8px 8px 0 0 !important;
}}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {{
    color: {t['accent']} !important;
    background-color: {t['accent_soft']} !important;
}}

/* Animations */
@keyframes fadeSlideUp {{
    from {{ opacity: 0; transform: translateY(8px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes sweepArc {{
    from {{ stroke-dashoffset: 329.87; }}
}}
@keyframes swingNeedle {{
    from {{ transform: rotate(-90deg); }}
}}

/* Hero Banner */
.hero-banner {{
    background: {t['bg_card']};
    border: 1px solid {t['border_card']};
    border-radius: 16px;
    padding: 18px 24px;
    margin-bottom: 14px;
    box-shadow: {t['shadow']};
    animation: fadeSlideUp 0.35s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.hero-badge {{
    display: inline-block;
    background: {t['accent_soft']};
    color: {t['accent']};
    border: 1px solid {t['border_card']};
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 8px;
}}
.main-header {{
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: {t['text_primary']};
    margin-bottom: 0.2rem;
    line-height: 1.2;
}}
.sub-header {{
    font-size: 0.94rem;
    color: {t['text_secondary']};
    margin-bottom: 0;
}}

/* Responsive 4-col KPI Grid */
.kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 6px;
}}
@media (max-width: 820px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
}}
.metric-card {{
    background: {t['bg_card']};
    border: 1px solid {t['border_card']};
    border-radius: 14px;
    padding: 16px 16px;
    text-align: left;
    box-shadow: {t['shadow']};
    transition: transform 0.2s ease, border-color 0.2s ease;
    animation: fadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.metric-card:hover {{
    transform: translateY(-2px);
    border-color: {t['accent']};
}}
.metric-title {{
    font-size: 0.72rem;
    font-weight: 700;
    color: {t['text_muted']};
    text-transform: uppercase;
    letter-spacing: 0.07em;
}}
.metric-value {{
    font-size: 1.65rem;
    font-weight: 800;
    font-family: 'JetBrains Mono', monospace;
    color: {t['text_primary']};
    margin-top: 6px;
    line-height: 1.15;
}}
.metric-caption {{
    font-size: 0.78rem;
    color: {t['text_muted']};
    margin-top: 5px;
}}

/* Cards & Panels */
.glass-panel {{
    background: {t['bg_card']};
    border: 1px solid {t['border_card']};
    border-radius: 14px;
    padding: 18px 20px;
    box-shadow: {t['shadow']};
    animation: fadeSlideUp 0.4s ease both;
    color: {t['text_secondary']};
}}
.glass-panel h4 {{
    color: {t['text_primary']};
    font-size: 1.03rem;
    font-weight: 700;
    margin: 0 0 10px 0;
}}
.glass-panel ul {{
    margin: 0;
    padding-left: 1.15rem;
}}
.glass-panel li {{
    margin-bottom: 8px;
    line-height: 1.5;
    color: {t['text_secondary']};
}}
.glass-panel strong {{
    color: {t['text_primary']};
}}
.glass-panel code {{
    background: {t['bg_subtle']};
    color: {t['accent']};
    border: 1px solid {t['border_card']};
    padding: 1px 6px;
    border-radius: 6px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.84em;
}}

.class-box-churn {{
    background: {t['danger_bg']};
    border: 1px solid {t['danger_border']};
    border-left: 5px solid {t['danger']};
    padding: 14px 16px;
    border-radius: 12px;
    animation: fadeSlideUp 0.35s ease both;
}}
.class-box-retain {{
    background: {t['success_bg']};
    border: 1px solid {t['success_border']};
    border-left: 5px solid {t['success']};
    padding: 14px 16px;
    border-radius: 12px;
    animation: fadeSlideUp 0.35s ease both;
}}

/* Inline SVG Gauge */
.gauge-card {{
    background: {t['bg_card']};
    border: 1px solid {t['border_card']};
    border-radius: 14px;
    padding: 16px 14px 14px 14px;
    text-align: center;
    box-shadow: {t['shadow']};
    animation: fadeSlideUp 0.35s ease both;
}}
.gauge-label {{
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: {t['text_muted']};
    margin-bottom: 4px;
}}
.gauge-arc-active {{
    animation: sweepArc 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.gauge-needle {{
    transform-origin: 140px 132px;
    animation: swingNeedle 0.85s cubic-bezier(0.22, 1, 0.36, 1) both;
}}
.gauge-pct {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.0rem;
    font-weight: 800;
    color: {t['text_primary']};
    margin-top: -6px;
    line-height: 1.1;
}}
.gauge-pill {{
    display: inline-block;
    margin-top: 8px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.05em;
}}

.tier-badge-high {{
    background-color: {t['danger_bg']};
    color: {t['danger']};
    border: 1px solid {t['danger_border']};
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
    display: inline-block;
}}
.tier-badge-moderate {{
    background-color: {t['warning_bg']};
    color: {t['warning']};
    border: 1px solid {t['warning_border']};
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
    display: inline-block;
}}
.tier-badge-low {{
    background-color: {t['success_bg']};
    color: {t['success']};
    border: 1px solid {t['success_border']};
    padding: 3px 10px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.82rem;
    display: inline-block;
}}

.disclaimer-box {{
    background: {t['bg_subtle']};
    border: 1px solid {t['border_card']};
    border-left: 4px solid {t['accent']};
    padding: 13px 16px;
    border-radius: 10px;
    font-size: 0.82rem;
    color: {t['text_secondary']};
    line-height: 1.55;
}}

.cf-card {{
    background: {t['bg_card']};
    border: 1px solid {t['border_card']};
    border-radius: 12px;
    padding: 13px 16px;
    margin-bottom: 10px;
    transition: transform 0.16s ease, border-color 0.16s ease;
    animation: fadeSlideUp 0.35s ease both;
}}
.cf-card:hover {{
    transform: translateX(4px);
    border-color: {t['success']};
}}

div[data-testid="stMetric"] {{
    background: {t['bg_card']} !important;
    border: 1px solid {t['border_card']} !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    box-shadow: {t['shadow']} !important;
}}
div[data-testid="stMetricLabel"] p {{
    color: {t['text_muted']} !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}}
div[data-testid="stMetricValue"] {{
    color: {t['text_primary']} !important;
    font-family: 'JetBrains Mono', monospace !important;
}}
</style>"""


def render_hero_banner(title: str, subtitle: str, badge_text: Optional[str] = None) -> str:
    """Returns compact HTML for a hero header banner."""
    badge_html = f'<div class="hero-badge">{escape(badge_text)}</div>' if badge_text else ""
    return (
        f'<div class="hero-banner">{badge_html}'
        f'<div class="main-header">{escape(title)}</div>'
        f'<div class="sub-header">{escape(subtitle)}</div></div>'
    )


def render_metric_card_html(
    title: str,
    value: str,
    caption: str,
    accent_color: Optional[str] = None,
    delay_ms: int = 0
) -> str:
    """Returns single-line HTML for a staggered animated metric card."""
    color_style = f"color:{accent_color};" if accent_color else ""
    return (
        f'<div class="metric-card" style="animation-delay:{delay_ms}ms;">'
        f'<div class="metric-title">{escape(title)}</div>'
        f'<div class="metric-value" style="{color_style}">{escape(value)}</div>'
        f'<div class="metric-caption">{escape(caption)}</div></div>'
    )


def render_kpi_grid_html(kpis: List[Dict], theme_mode: str = "light") -> str:
    """Renders a 4-column responsive pure-CSS KPI grid (zero indentation)."""
    t = get_theme_tokens(theme_mode)
    cards = []
    for idx, item in enumerate(kpis):
        color = item.get("color", t["text_primary"])
        cards.append(
            render_metric_card_html(
                title=str(item.get("label", "")),
                value=str(item.get("display", "")),
                caption=str(item.get("caption", "")),
                accent_color=color,
                delay_ms=idx * 60,
            )
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def render_inline_gauge_html(
    prob: float,
    threshold: float = 0.57,
    theme_mode: str = "light",
    label: str = "Estimated Churn Probability"
) -> str:
    """Renders an inline SVG semicircular radial gauge cleanly without Markdown interference."""
    t = get_theme_tokens(theme_mode)
    p = max(0.0, min(1.0, float(prob)))
    tau = max(0.0, min(1.0, float(threshold)))

    if p >= tau:
        arc_color = t["danger"]
        pill_bg = t["danger_bg"]
        pill_border = t["danger_border"]
        status_text = "HIGH RISK • CLASS 1"
    elif p >= 0.35:
        arc_color = t["warning"]
        pill_bg = t["warning_bg"]
        pill_border = t["warning_border"]
        status_text = "MODERATE RISK • CLASS 0"
    else:
        arc_color = t["success"]
        pill_bg = t["success_bg"]
        pill_border = t["success_border"]
        status_text = "LOW RISK • CLASS 0"

    arc_len = 329.87
    target_offset = arc_len * (1.0 - p)
    needle_deg = -90.0 + (p * 180.0)

    tau_rad = math.pi * (1.0 - tau)
    tx1 = 140.0 + 93.0 * math.cos(tau_rad)
    ty1 = 132.0 - 93.0 * math.sin(tau_rad)
    tx2 = 140.0 + 117.0 * math.cos(tau_rad)
    ty2 = 132.0 - 117.0 * math.sin(tau_rad)
    tx_lbl = 140.0 + 129.0 * math.cos(tau_rad)
    ty_lbl = 132.0 - 129.0 * math.sin(tau_rad)

    return (
        f'<div class="gauge-card">'
        f'<div class="gauge-label">{escape(label)}</div>'
        f'<svg viewBox="0 0 280 156" style="width:100%;max-width:290px;height:auto;display:block;margin:0 auto;">'
        f'<path d="M 35 132 A 105 105 0 0 1 245 132" fill="none" stroke="{t["gauge_track"]}" stroke-width="18" stroke-linecap="round"/>'
        f'<path d="M 35 132 A 105 105 0 0 1 245 132" fill="none" stroke="{arc_color}" stroke-width="18" stroke-linecap="round" stroke-dasharray="{arc_len:.2f}" stroke-dashoffset="{target_offset:.2f}" class="gauge-arc-active"/>'
        f'<line x1="{tx1:.1f}" y1="{ty1:.1f}" x2="{tx2:.1f}" y2="{ty2:.1f}" stroke="{t["accent"]}" stroke-width="3" stroke-linecap="round"/>'
        f'<text x="{tx_lbl:.1f}" y="{ty_lbl:.1f}" text-anchor="middle" fill="{t["accent"]}" font-size="10" font-weight="700">τ={tau:.2f}</text>'
        f'<g class="gauge-needle" style="transform:rotate({needle_deg:.2f}deg);">'
        f'<polygon points="137,132 140,46 143,132" fill="{t["text_primary"]}" opacity="0.9"/>'
        f'<circle cx="140" cy="132" r="7" fill="{arc_color}" stroke="{t["text_primary"]}" stroke-width="2"/>'
        f'</g>'
        f'<text x="26" y="150" font-size="10" fill="{t["text_muted"]}" text-anchor="middle">0%</text>'
        f'<text x="254" y="150" font-size="10" fill="{t["text_muted"]}" text-anchor="middle">100%</text>'
        f'</svg>'
        f'<div class="gauge-pct">{p * 100:.1f}%</div>'
        f'<div class="gauge-pill" style="color:{arc_color};background:{pill_bg};border:1px solid {pill_border};">{status_text}</div>'
        f'</div>'
    )


def generate_risk_dossier_html(
    customer_dict: Dict,
    prob: float,
    is_churn: bool,
    threshold: float,
    risk_tier: str,
    log_odds_z: float,
    intercept: float,
    churn_drivers: Optional[pd.DataFrame],
    retention_drivers: Optional[pd.DataFrame],
    counterfactuals_df: Optional[pd.DataFrame],
    twins_summary: Dict
) -> str:
    """Generates a self-contained printable HTML Customer Risk & Retention Action Dossier."""
    status_color = "#DC2626" if is_churn else "#059669"
    status_label = "Class 1 — Predicted Churn Risk" if is_churn else "Class 0 — Predicted Retained"

    profile_rows = "".join(
        f"<tr><td style='font-weight:600;color:#475569;'>{escape(str(k))}</td>"
        f"<td>{escape(str(v))}</td></tr>"
        for k, v in customer_dict.items()
    )

    def _driver_list(df, sign_color):
        if df is None or df.empty:
            return "<li>No major drivers above threshold.</li>"
        return "".join(
            f"<li><code>{escape(str(r['ReadableName']))}</code>: "
            f"<strong style='color:{sign_color};'>{r['Contribution']:+.3f}</strong> log-odds</li>"
            for _, r in df.iterrows()
        )

    cf_rows = ""
    if counterfactuals_df is not None and not counterfactuals_df.empty:
        for _, r in counterfactuals_df.head(5).iterrows():
            cf_rows += (
                f"<tr><td>{escape(str(r['Action Plan']))}</td>"
                f"<td>{r['New Probability']*100:.1f}%</td>"
                f"<td style='color:#059669;font-weight:700;'>{r['Delta Prob']*100:+.1f}%</td>"
                f"<td>{escape(str(r['Outcome']))}</td></tr>"
            )
    else:
        cf_rows = "<tr><td colspan='4'>Customer is already below the retention threshold.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Customer Churn Risk Dossier</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0F172A; max-width: 900px; margin: 32px auto; padding: 0 20px; line-height: 1.5; }}
    .header {{ border-bottom: 2px solid #E2E8F0; padding-bottom: 14px; margin-bottom: 20px; display: flex; justify-content: space-between; align-items: baseline; }}
    .badge {{ display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 700; color: white; background: {status_color}; font-size: 13px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 20px; }}
    .card {{ border: 1px solid #E2E8F0; border-radius: 10px; padding: 16px; background: #F8FAFC; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #E2E8F0; }}
    th {{ background: #F1F5F9; color: #334155; }}
    h2 {{ font-size: 16px; margin: 18px 0 8px 0; color: #1E3A8A; }}
    .note {{ font-size: 12px; color: #475569; background: #F1F5F9; padding: 12px; border-left: 4px solid #3B82F6; border-radius: 6px; margin-top: 20px; }}
    @media print {{ body {{ margin: 12px; }} }}
</style>
</head>
<body>
    <div class="header">
        <div>
            <h1 style="margin:0;font-size:22px;">Customer Churn Risk &amp; Retention Dossier</h1>
            <div style="font-size:13px;color:#64748B;">Balanced Logistic Regression | Decision Threshold &tau; = {threshold:.2f}</div>
        </div>
        <span class="badge">{status_label}</span>
    </div>

    <div class="grid">
        <div class="card">
            <div style="font-size:12px;color:#64748B;text-transform:uppercase;font-weight:700;">Estimated Churn Probability</div>
            <div style="font-size:34px;font-weight:800;color:{status_color};">{prob*100:.1f}%</div>
            <div style="font-size:13px;color:#334155;">Risk Tier: <strong>{escape(risk_tier)}</strong> | Total Log-Odds (z): <strong>{log_odds_z:+.3f}</strong> | Intercept (b): <strong>{intercept:+.3f}</strong></div>
        </div>
        <div class="card">
            <div style="font-size:12px;color:#64748B;text-transform:uppercase;font-weight:700;">Historical Cohort Twins</div>
            <div style="font-size:22px;font-weight:800;color:#1E3A8A;">{twins_summary.get('churned_count', 0)} / {twins_summary.get('total', 5)} Churned</div>
            <div style="font-size:13px;color:#334155;">Observed historical churn rate among top {twins_summary.get('total', 5)} nearest neighbors in standardized feature space: <strong>{twins_summary.get('churn_rate', 0)*100:.0f}%</strong>.</div>
        </div>
    </div>

    <div class="grid">
        <div class="card">
            <h2 style="margin-top:0;">Positive Churn Drivers (Log-Odds)</h2>
            <ul>{_driver_list(churn_drivers, '#DC2626')}</ul>
        </div>
        <div class="card">
            <h2 style="margin-top:0;">Protective Retention Drivers (Log-Odds)</h2>
            <ul>{_driver_list(retention_drivers, '#059669')}</ul>
        </div>
    </div>

    <h2>Actionable Counterfactual Retention Plans</h2>
    <table>
        <thead><tr><th>Recommended Change(s)</th><th>New Prob</th><th>Change</th><th>Resulting Status</th></tr></thead>
        <tbody>{cf_rows}</tbody>
    </table>

    <h2>Customer Profile Snapshot (19 Attributes)</h2>
    <table><tbody>{profile_rows}</tbody></table>

    <div class="note">
        <strong>Methodological Note:</strong> Probabilities are sigmoid outputs from a balanced Logistic Regression pipeline without independent empirical calibration. Feature contributions represent linear shifts in log-odds (w<sub>i</sub> &middot; x<sub>i</sub>) and observational associations rather than confirmed causal effects.
    </div>
</body>
</html>
"""
