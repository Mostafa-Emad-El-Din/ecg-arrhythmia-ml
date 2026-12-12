"""Navigation, theme and cached app resources."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.ecgml.config import ARTIFACTS, SHIPPED
from src.ecgml.constants import CLASS_COLORS, CLASS_LONG, CLASS_NAMES, DISCLAIMER, MODEL_LABELS, WEB_IDS
from src.ecgml.registry import Registry
from src.ecgml.utils import read_json

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
STYLES = """
<style>
[data-testid="stMainBlockContainer"] {max-width: 1260px; padding-top: 3.1rem;}
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {line-height: 1.55;}
[data-testid="stMetricValue"] {color: #7eead0; font-variant-numeric: tabular-nums;}
[data-testid="stMetric"] {background: #17242b; border: 1px solid #2b3b43; border-radius: 10px; padding: 1rem;}
.brand-label {color: #7eead0; font-weight: 700; font-size: .81rem; letter-spacing: .14em; text-transform: uppercase;}
[data-testid="stHeading"] h1 {letter-spacing: -.04em; line-height: 1.02; margin-bottom: .45em;}
[data-testid="stCaptionContainer"] a {color: #7eead0;}
@media(max-width:700px){
  [data-testid="stMainBlockContainer"] {padding-top: 2.2rem;}
  [data-testid="stMetric"] {padding: .65rem;}
}
</style>
"""


def session_registry() -> Registry:
    if "registry" not in st.session_state:
        folder = ARTIFACTS / "user_models"
        folder.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(prefix="session-", dir=folder, ignore_cleanup_errors=True)
        st.session_state.session_storage = temporary
        st.session_state.registry = Registry(user_root=Path(temporary.name))
    return st.session_state.registry


def model_label(model_id: str) -> str:
    row = session_registry().get(model_id)
    if row["source"] == "preset":
        return row["display_name"]
    label = MODEL_LABELS[row["name"]]
    return label if row["source"] == "base" else f"{label} · adapted {model_id[-6:]}"


def init_page(title: str, summary: str) -> Registry:
    st.set_page_config(page_title=f"{title} · CardioTrace", layout="wide", page_icon="〰️")
    st.markdown(STYLES, unsafe_allow_html=True)
    registry = session_registry()
    with st.sidebar:
        st.markdown("### CardioTrace")
        st.caption("Team 8 · ECG Research Lab")
        st.divider()
        st.caption(DISCLAIMER)
        available = {row["model_id"]: row for row in registry.list_models()}
        choices = [name for name in WEB_IDS if name in available]
        if choices:
            current = available.get(registry.active, {})
            session_model = current.get("source") == "user"
            active = current.get("parent_id") if session_model else registry.active
            key = f"active_{title}"
            st.session_state[key] = active if active in choices else choices[0]

            def remember():
                registry.set_active(st.session_state[key])
                st.session_state.pop("prediction", None)

            st.selectbox("Active model", choices, format_func=model_label, key=key, on_change=remember)
            if session_model:
                st.info(f"Session override · {model_label(registry.active)}")
                if st.button("Return to preset"):
                    remember()
                    st.rerun()
            elif registry.active not in choices:
                remember()
    st.markdown('<p class="brand-label">CardioTrace Research Lab</p>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(summary)
    return registry


@st.cache_data(show_spinner=False)
def artifact_json(relative: str) -> dict:
    return read_json(ARTIFACTS / relative)


@st.cache_data(show_spinner=False)
def sample(name: str) -> bytes:
    return (SHIPPED / name).read_bytes()


@st.cache_resource(max_entries=5, show_spinner=False)
def _base_predictor(model_id: str):
    import torch

    torch.set_num_threads(2)
    return Registry().load_predictor(model_id)


def get_predictor(registry: Registry, model_id: str):
    if registry.get(model_id)["source"] in {"base", "preset"}:
        return _base_predictor(model_id)
    return registry.load_predictor(model_id)


def plot(figure: go.Figure, *, key: str | None = None, height: int = 325) -> None:
    figure.update_layout(template="plotly_dark", height=height, margin=dict(l=12, r=12, t=30, b=8),
                         paper_bgcolor="#101820", plot_bgcolor="#16232b", font_color="#e9f2f1",
                         legend=dict(orientation="h", y=1.12), colorway=list(CLASS_COLORS.values()))
    st.plotly_chart(figure, width="stretch", key=key, config={"displaylogo": False, "scrollZoom": False})


def signal_figure(series: dict[str, np.ndarray], colors: dict[str, str] | None = None) -> go.Figure:
    figure = go.Figure()
    for label, x in series.items():
        color = (colors or CLASS_COLORS).get(label, CLASS_COLORS["N"])
        figure.add_scatter(x=np.arange(len(x)) * 8, y=x, name=label, mode="lines", line=dict(color=color, width=2))
    figure.update_xaxes(title="Time (ms)")
    figure.update_yaxes(title="Scaled amplitude")
    return figure


def confusion(matrix: list, normalized: bool = False) -> go.Figure:
    return go.Figure(go.Heatmap(
        z=matrix, x=CLASS_NAMES, y=CLASS_NAMES, colorscale="Teal", texttemplate="%{z:.1%}" if normalized else "%{z}",
        colorbar={"title": "Share" if normalized else "Beats"},
    )).update_layout(xaxis_title="Predicted class", yaxis_title="True class", yaxis_autorange="reversed")


def legend() -> None:
    for code, name in CLASS_LONG.items():
        st.markdown(f'<span style="color:{CLASS_COLORS[code]};font-weight:700">{code}</span> &nbsp; {name}',
                    unsafe_allow_html=True)
