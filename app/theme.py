"""Shared NAVCORP styling and safety disclaimer for Streamlit pages."""
import streamlit as st


DISCLAIMER = "Student project. Not a medical device. Not for diagnosis or clinical use."
LIGHT_CHART_COLORS = ["#000055", "#4B55B8", "#8D94D4", "#5F6B7A", "#B9BDDD"]
DARK_CHART_COLORS = ["#B9BDDD", "#8D94D4", "#E9EBFA", "#A4A9C9", "#6F78D1"]


def apply_theme() -> None:
    """Apply shared typography and theme-aware heading, metric, and footer styles."""
    st.markdown(
        """
        <style>
        :root {
            --navcorp-brand-navy: #000055;
        }
        html, body, [data-testid="stAppViewContainer"] {
            font-family: "Geist", "Segoe UI", sans-serif;
        }
        [data-testid="stAppViewContainer"] h1,
        [data-testid="stAppViewContainer"] h2,
        [data-testid="stAppViewContainer"] h3 {
            font-family: "Big Shoulders Display", "Arial Narrow", sans-serif;
            color: light-dark(
                var(--navcorp-brand-navy),
                color-mix(in srgb, CanvasText 65%, var(--navcorp-brand-navy) 35%)
            ) !important;
        }
        [data-testid="stAppViewContainer"] h1 {
            text-transform: uppercase;
        }
        [data-testid="stAppViewContainer"] .block-container {
            max-width: 1200px;
            padding-top: 3.5rem;
            padding-bottom: 4.5rem;
        }
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] div,
        [data-testid="stMetricValue"] span {
            color: CanvasText !important;
            font-family: "Geist", "Segoe UI", sans-serif;
            font-size: clamp(1.15rem, 1.7vw, 1.45rem) !important;
            line-height: 1.2;
            white-space: nowrap;
            overflow: visible;
            text-overflow: clip;
        }
        .cm {
            max-width: 500px;
            margin: 0 auto;
            font-family: "Geist", "Segoe UI", sans-serif;
            font-size: 0.875rem;
        }
        .cm-title, .cm-foot { padding-left: 3.5rem; text-align: center; }
        .cm-title { font-weight: 600; }
        .cm-foot { margin-top: 0.5rem; }
        .cm-body { display: flex; align-items: center; }
        .cm-side {
            width: 1.5rem;
            writing-mode: vertical-rl;
            transform: rotate(180deg);
            text-align: center;
        }
        .cm-grid {
            flex: 1;
            display: grid;
            grid-template-columns: 2rem repeat(5, minmax(0, 1fr));
            gap: 4px;
        }
        .cm-label { display: grid; place-items: center; min-height: 1.75rem; }
        .cm-cell {
            display: grid;
            place-items: center;
            aspect-ratio: 1.15;
            border-radius: 6px;
            font-variant-numeric: tabular-nums;
            animation: cm-in 380ms cubic-bezier(0.2, 0.8, 0.2, 1) both;
        }
        .cm-right { outline: 2px solid #8D94D4; outline-offset: -1px; }
        @keyframes cm-in {
            from { opacity: 0; transform: scale(0.6); }
        }
        @media (prefers-reduced-motion: reduce) {
            .cm-cell { animation: none; }
        }
        .app-disclaimer {
            position: fixed;
            z-index: 1000;
            right: 0;
            bottom: 0;
            left: 0;
            padding: 0.65rem 1rem;
            border-top: 1px solid color-mix(in srgb, CanvasText 22%, transparent);
            font-family: "Geist", "Segoe UI", sans-serif;
            font-size: 0.875rem;
            line-height: 1.4;
            text-align: center;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _active_theme_type() -> str:
    """Read the client theme type, falling back to the configured base."""
    try:
        theme_type = st.context.theme.type
    except (AttributeError, RuntimeError):
        theme_type = None
    if theme_type in ("light", "dark"):
        return theme_type

    configured_base = st.get_option("theme.base")
    return configured_base if configured_base in ("light", "dark") else "light"


def chart_colors() -> dict[str, object]:
    """Return Matplotlib colors for the active Streamlit light or dark theme."""
    theme_type = _active_theme_type()
    prefix = f"theme.{theme_type}"
    dark = theme_type == "dark"
    text = st.get_option(f"{prefix}.textColor")
    primary = st.get_option(f"{prefix}.primaryColor")
    if dark:
        return {
            "figure": "none",
            "axes": "none",
            "text": text or "#F3F5F9",
            "primary": primary or "#8D94D4",
            "muted": "#B9BDDD",
            "grid": "#444A68",
            "series": DARK_CHART_COLORS,
            "confusion": ["#101230", "#2A2D52", "#8D94D4", "#F3F5F9"],
            "annotation_low": text or "#F3F5F9",
            "annotation_high": "#101230",
        }
    return {
        "figure": "none",
        "axes": "none",
        "text": text or "#101230",
        "primary": primary or "#000055",
        "muted": "#5F6B7A",
        "grid": "#D5D8E6",
        "series": LIGHT_CHART_COLORS,
        "confusion": ["#FFFFFF", "#B9BDDD", "#4B55B8", "#000055"],
        "annotation_low": text or "#101230",
        "annotation_high": "#FFFFFF",
    }


def style_chart(figure) -> None:
    """Make an existing Matplotlib figure transparent and theme-readable."""
    colors = chart_colors()
    figure.patch.set_facecolor(colors["figure"])
    figure.patch.set_alpha(0)
    if figure._suptitle is not None:
        figure._suptitle.set_color(colors["text"])
    for text in figure.texts:
        text.set_color(colors["text"])
    for axis in figure.axes:
        axis.set_facecolor(colors["axes"])
        axis.tick_params(colors=colors["text"])
        axis.xaxis.label.set_color(colors["text"])
        axis.yaxis.label.set_color(colors["text"])
        axis.title.set_color(colors["text"])
        for spine in axis.spines.values():
            spine.set_color(colors["grid"])
        for gridline in (*axis.get_xgridlines(), *axis.get_ygridlines()):
            gridline.set_color(colors["grid"])
        for text in axis.texts:
            if text.get_color() in ("black", "#000000"):
                text.set_color(colors["text"])
        legend = axis.get_legend()
        if legend is not None:
            legend.get_frame().set_facecolor("none")
            legend.get_frame().set_edgecolor(colors["grid"])
            for text in legend.get_texts():
                text.set_color(colors["text"])
            if legend.get_title() is not None:
                legend.get_title().set_color(colors["text"])


def render_disclaimer() -> None:
    """Render the required fixed footer disclaimer."""
    theme = f"theme.{_active_theme_type()}"
    background = st.get_option(f"{theme}.backgroundColor") or "Canvas"
    text = st.get_option(f"{theme}.textColor") or "CanvasText"
    st.markdown(
        f'<div class="app-disclaimer" role="contentinfo" '
        f'style="background: {background}; color: {text}">{DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )
