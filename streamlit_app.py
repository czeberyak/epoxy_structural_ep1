"""
streamlit_app.py

Интерактивная демонстрация EpoxyStructural-EP1: суррогатная RSM-модель
Tg/LSS, конкурентный бенчмарк (Henkel/3M/Sika) и патентный ландшафт
toughening-механизмов для 2K EP структурного клея (Epon 828 + IPDA +
core-shell rubber модификатор + минеральный наполнитель).

RSM-модель обучена на SYNTHETIC данных (см. src/models/surrogate.py,
notebooks/03_surrogate_rsm.ipynb) - proof-of-concept демонстрация
методологии DoE -> RSM -> Desirability, не производственный
предсказательный инструмент. Патентный ландшафт - инженерная карта
публичного поиска, не юридическое FTO-заключение.

Запуск:  streamlit run streamlit_app.py   (или `make streamlit`)
Требует: data/03_processed/rsm_{tg,lss}_model.pickle (`make run-pipeline`)
         data/01_raw/competitor_tds_reference.json, patent_landscape.json
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
import streamlit as st

from src.analysis.doe_generator import FACTOR_RANGES
from src.features.stoichiometry import RESINS, HARDENERS, formulation_per_100g
from src.models.surrogate import desirability_larger_is_better, overall_desirability
from src.data_collection.parser import load_reference_dataset
from src.data_collection.patent_analyzer import (
    load_patent_landscape,
    summarize_by_theme,
    FTO_DISCLAIMER,
)

st.set_page_config(page_title="EpoxyStructural-EP1", page_icon="🧪", layout="centered")

st.title("🧪 EpoxyStructural-EP1")
st.caption(
    "2K EP структурный клей (Epon 828 + IPDA + CSR-модификатор + "
    "минеральный наполнитель) · Materials Informatics demo"
)

st.warning(
    "**In silico демонстрация.** RSM-модель предсказания обучена на "
    "**SYNTHETIC** данных (см. Limitations в README и "
    "`notebooks/03_surrogate_rsm.ipynb`), не на реальных лабораторных "
    "измерениях. Proof-of-concept методологии Materials Informatics "
    "(DoE + RSM + Desirability Function), НЕ производственная рецептура. "
    "Требуется лабораторная верификация.",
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


@st.cache_data
def load_competitor_data():
    try:
        return load_reference_dataset()
    except FileNotFoundError:
        return None


@st.cache_data
def load_patents():
    try:
        return load_patent_landscape()
    except FileNotFoundError:
        return None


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

tab_calc, tab_bench, tab_patents = st.tabs(
    ["🧮 Калькулятор рецептуры", "📊 Конкурентный бенчмарк", "📜 Патентный ландшафт"]
)

# ============================================================================
# TAB 1: Калькулятор рецептуры (RSM predictor)
# ============================================================================
with tab_calc:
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
  (Pascault & Williams) для связи Tg со степенью конверсии.
- **Этап 3 (synthetic surrogate):** Box-Behnken DOE (15 точек) → синтетические
  измерения с физически обоснованным шумом → квадратичная RSM (Tg: R²≈0.97,
  LSS: R²≈0.95) → Desirability Function.
- Полный перечень допущений - в README.md → Limitations & Assumptions.
            """
        )

# ============================================================================
# TAB 2: Конкурентный бенчмарк
# ============================================================================
with tab_bench:
    st.subheader("Tg / LSS: наша рецептура против открытых TDS конкурентов")
    st.caption(
        "Реальные данные из открытых технических спецификаций Henkel, 3M, Sika "
        "(прямые ссылки производителей, см. `data/01_raw/competitor_tds_reference.json`)."
    )

    competitor_data = load_competitor_data()
    if competitor_data is None:
        st.info(
            "Файл `data/01_raw/competitor_tds_reference.json` не найден - "
            "скопируйте его из архива Этапа 1 в эту директорию репозитория."
        )
    else:
        records = competitor_data["records"]
        bench_df = pd.DataFrame(records)
        bench_df["label"] = bench_df["manufacturer"] + " " + bench_df["product_name"]

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))

        ax = axes[0]
        plot_df = bench_df.dropna(subset=["tg_c"])
        ax.barh(plot_df["label"], plot_df["tg_c"], color="#94a3b8")
        ax.barh(["Ваша рецептура"], [tg_pred], color="#16a34a")
        ax.axvline(TG_MIN, color="#dc2626", ls="--", lw=1.2, label=f"Цель >{TG_MIN:.0f}°C")
        ax.set_xlabel("Tg, °C")
        ax.set_title("Glass Transition Temperature")
        ax.legend(fontsize=7, loc="lower right")

        ax = axes[1]
        plot_df2 = bench_df.dropna(subset=["lap_shear_mpa"])
        ax.barh(plot_df2["label"], plot_df2["lap_shear_mpa"], color="#c4b5fd")
        ax.barh(["Ваша рецептура"], [lss_pred], color="#16a34a")
        ax.axvline(LSS_MIN, color="#dc2626", ls="--", lw=1.2, label=f"Цель >{LSS_MIN:.0f} МПа")
        ax.set_xlabel("Lap Shear Strength, МПа")
        ax.set_title("Lap Shear Strength")
        ax.legend(fontsize=7, loc="lower right")

        plt.tight_layout()
        st.pyplot(fig)
        st.caption(
            f"🟢 «Ваша рецептура» = текущий выбор на вкладке «Калькулятор рецептуры» "
            f"(r={r:.2f}, модификатор={modifier_pct:.0f}%, наполнитель={filler_pct:.0f}%) → "
            f"RSM-прогноз Tg={tg_pred:.1f}°C, LSS={lss_pred:.1f} МПа."
        )

        st.divider()
        st.markdown("**Извлечённые данные (полные записи)**")
        display_cols = ["manufacturer", "product_name", "mix_ratio", "tg_c",
                         "lap_shear_mpa", "lap_shear_substrate", "shore_d", "source_url"]
        st.dataframe(bench_df[display_cols], hide_index=True, use_container_width=True)

        with st.expander("⚠️ Наблюдение: расхождение с рынком"):
            st.markdown(
                "Реальный Tg конкурентных toughened-продуктов (62-90°C по найденным TDS) "
                "заметно ниже RSM-оптимума нашей synthetic-модели (~132°C). Открытый вопрос "
                "для лабораторной верификации - требует подтверждения либо перекалибровки "
                "коэффициента влияния модификатора в суррогатной модели. См. README → "
                "Limitations & Assumptions."
            )

# ============================================================================
# TAB 3: Патентный ландшафт
# ============================================================================
with tab_patents:
    st.error(
        f"⚠️ **{FTO_DISCLAIMER}**",
        icon="⚖️",
    )

    patents_data = load_patents()
    if patents_data is None:
        st.info(
            "Файл `data/01_raw/patent_landscape.json` не найден - "
            "скопируйте его из архива Этапа 1 в эту директорию репозитория."
        )
    else:
        by_theme = summarize_by_theme(patents_data)
        theme_labels = {
            "core_shell_rubber_toughening": "🔵 Core-shell rubber (CSR) toughening",
            "blocked_isocyanate_pu_toughening": "🟣 Blocked-isocyanate PU toughening",
            "high_temperature_service_range": "🟠 Широкий температурный диапазон эксплуатации",
        }

        for theme, plist in by_theme.items():
            st.markdown(f"### {theme_labels.get(theme, theme)}")
            note = patents_data.get("thematic_summary", {}).get(theme, {}).get("note")
            if note:
                st.caption(note)
            for p in plist:
                full = next(
                    x for x in patents_data["patents"] if x["patent_number"] == p["patent_number"]
                )
                with st.expander(f"[{p['assignee']}] {p['patent_number']} — {p['title']}"):
                    st.markdown(full["summary_paraphrased"])
                    st.caption(full["relevance_note"])
                    st.markdown(f"🔗 [{p['url']}]({p['url']})")
            st.write("")

        st.divider()
        st.warning(FTO_DISCLAIMER, icon="⚖️")

st.caption(
    "EpoxyStructural-EP1 · Materials Informatics demo · "
    "github.com/czeberyak/epoxy_structural_ep1"
)
