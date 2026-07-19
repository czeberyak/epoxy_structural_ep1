"""
streamlit_app.py

Интерактивная демонстрация суррогатной RSM-модели EpoxyStructural-EP1:
предсказание Tg и Lap Shear Strength для рецептуры 2K EP клея
(Epon 828 + IPDA + core-shell rubber модификатор + минеральный наполнитель).

ВАЖНО: RSM-модель обучена на SYNTHETIC данных (см. src/models/surrogate.py,
notebooks/03_surrogate_rsm.ipynb) - proof-of-concept демонстрация
методологии DoE -> RSM -> Desirability, а не производственный
предсказательный инструмент. Требует лабораторной верификации.

Запуск:  streamlit run streamlit_app.py   (или `make streamlit`)
Требует: data/03_processed/rsm_tg_model.pickle и rsm_lss_model.pickle
         (создаются `make run-pipeline` / notebooks/03_surrogate_rsm.ipynb)
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import statsmodels.api as sm
import streamlit as st

from src.analysis.doe_generator import FACTOR_RANGES
from src.features.stoichiometry import RESINS, HARDENERS, formulation_per_100g
from src.models.surrogate import desirability_larger_is_better, overall_desirability

st.set_page_config(page_title="EpoxyStructural-EP1", page_icon="🧪", layout="centered")

st.title("🧪 EpoxyStructural-EP1")
st.caption(
    "2K EP структурный клей (Epon 828 + IPDA + CSR-модификатор + "
    "минеральный наполнитель) · суррогатная RSM-модель"
)

st.warning(
    "**In silico демонстрация.** Модель предсказания обучена на "
    "**SYNTHETIC** данных (см. Limitations в README и "
    "`notebooks/03_surrogate_rsm.ipynb`), не на реальных лабораторных "
    "измерениях. Результаты - proof-of-concept методологии Materials "
    "Informatics (DoE + RSM + Desirability Function), НЕ производственные "
    "рецептуры. Требуется лабораторная верификация (DSC на Tg, испытание "
    "внахлёст на алюминии на LSS).",
    icon="⚠️",
)


def _encode(x: float, low: float, high: float) -> float:
    mid, half = (low + high) / 2.0, (high - low) / 2.0
    return (x - mid) / half


@st.cache_resource
def load_models():
    processed_dir = _PROJECT_ROOT / "data" / "03_processed"
    tg_path = processed_dir / "rsm_tg_model.pickle"
    lss_path = processed_dir / "rsm_lss_model.pickle"
    if not tg_path.exists() or not lss_path.exists():
        return None, None
    return sm.load(str(tg_path)), sm.load(str(lss_path))


tg_model, lss_model = load_models()
models_loaded = tg_model is not None and lss_model is not None

if not models_loaded:
    st.error(
        "RSM-модели не найдены в `data/03_processed/`. Запустите "
        "`make run-pipeline` (или `python scripts/run_pipeline.py`), "
        "чтобы сгенерировать `rsm_tg_model.pickle` и `rsm_lss_model.pickle`, "
        "затем перезапустите приложение."
    )
    st.stop()

st.subheader("Рецептура")
col1, col2, col3 = st.columns(3)
with col1:
    r = st.slider(
        "Стехиометрия r", *FACTOR_RANGES["r"], value=1.0, step=0.01,
        help="[amine H]/[epoxy]. r=1.0 - точная стехиометрия Epon828/IPDA.",
    )
with col2:
    modifier_pct = st.slider(
        "Модификатор (CSR), %", *FACTOR_RANGES["modifier_pct"],
        value=10.0, step=0.5,
    )
with col3:
    filler_pct = st.slider(
        "Наполнитель, %", *FACTOR_RANGES["filler_pct"],
        value=15.0, step=0.5,
    )

x_new = pd.DataFrame(
    [
        {
            "r_coded": _encode(r, *FACTOR_RANGES["r"]),
            "modifier_coded": _encode(modifier_pct, *FACTOR_RANGES["modifier_pct"]),
            "filler_coded": _encode(filler_pct, *FACTOR_RANGES["filler_pct"]),
        }
    ]
)

tg_pred = float(tg_model.predict(x_new).iloc[0])
lss_pred = float(lss_model.predict(x_new).iloc[0])

TG_MIN, TG_TARGET = 80.0, 120.0
LSS_MIN, LSS_TARGET = 20.0, 30.0

d_tg = float(desirability_larger_is_better(tg_pred, TG_MIN, TG_TARGET))
d_lss = float(desirability_larger_is_better(lss_pred, LSS_MIN, LSS_TARGET))
d_overall = float(overall_desirability([d_tg], [d_lss])[0])

st.subheader("Прогноз свойств (суррогатная RSM-модель)")
m1, m2, m3 = st.columns(3)
m1.metric("Predicted Tg", f"{tg_pred:.1f} °C", delta=f"{tg_pred - TG_MIN:+.1f} vs {TG_MIN:.0f}°C")
m2.metric("Estimated LSS", f"{lss_pred:.1f} МПа", delta=f"{lss_pred - LSS_MIN:+.1f} vs {LSS_MIN:.0f}МПа")
m3.metric("Desirability", f"{d_overall:.2f}", help="Harrington/Derringer-Suich, 0..1")

if tg_pred >= TG_MIN and lss_pred >= LSS_MIN:
    st.success("Формула проходит оба целевых требования (in silico, RSM-прогноз).")
else:
    st.error("Формула НЕ проходит одно или оба целевых требования (in silico, RSM-прогноз).")

st.subheader("Граммовки на 100 г смеси")
formulation = formulation_per_100g(
    RESINS["epon828"].eew, HARDENERS["ipda"].ahew, r, modifier_pct, filler_pct,
)
st.dataframe(
    pd.DataFrame(
        [
            {"Компонент": "Epon 828 (EEW={:.1f})".format(RESINS["epon828"].eew), "г / 100г смеси": formulation["resin_g"]},
            {"Компонент": "IPDA (AHEW={:.0f})".format(HARDENERS["ipda"].ahew), "г / 100г смеси": formulation["hardener_g"]},
            {"Компонент": "Модификатор (CSR)", "г / 100г смеси": formulation["modifier_g"]},
            {"Компонент": "Наполнитель", "г / 100г смеси": formulation["filler_g"]},
        ]
    ),
    hide_index=True,
    use_container_width=True,
)

with st.expander("Методология и источники"):
    st.markdown(
        """
- **Этап 2 (реальная физика):** EEW/AHEW - открытые TDS; уравнение ДиБенедетто
  (Pascault & Williams) для связи Tg со степенью конверсии. См.
  `src/features/stoichiometry.py`, `notebooks/02_stoichiometry_eda.ipynb`.
- **Этап 3 (synthetic surrogate):** Box-Behnken DOE (15 точек) → синтетические
  "лабораторные" измерения с физически обоснованным шумом (σ(EEW)=2%,
  σ(Tg)=3°C DSC) → квадратичная RSM (Tg: R²≈0.97, LSS: R²≈0.95) →
  Desirability Function (Harrington/Derringer-Suich). См.
  `src/models/surrogate.py`, `notebooks/03_surrogate_rsm.ipynb`.
- Полный перечень допущений - в README.md → Limitations & Assumptions.
        """
    )

st.caption(
    "EpoxyStructural-EP1 · Materials Informatics demo · "
    "github.com/czeberyak/epoxy_structural_ep1"
)
