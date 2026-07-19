"""
src/models/surrogate.py

Суррогатное моделирование Tg и Lap Shear Strength (LSS) для 2K EP клея:
генерация синтетических "лабораторных" данных с физически обоснованным
шумом, квадратичная RSM (Response Surface Methodology), Desirability
Function (Harrington / Derringer-Suich) для многокритериальной
оптимизации.

СТАТУС ДАННЫХ: всё содержимое этого модуля - SYNTHETIC / IN SILICO.
В отличие от src/features/stoichiometry.py (Этап 2, физика на реальных
константах TDS/литературы), здесь строится ГИПОТЕТИЧЕСКАЯ модель
"истинной" зависимости свойств от рецептуры - она нужна как
proof-of-concept генератор данных для демонстрации пайплайна
DoE -> RSM -> Desirability. Ни один из коэффициентов ниже не является
прямой цитатой из статьи/TDS - все явно помечены как synthetic/assumed
(см. README -> Limitations & Assumptions).

Модель "истинной" зависимости (для генерации синтетики)
----------------------------------------------------------
    Tg_inf(r, modifier%, filler%) = Tg_inf_stoich
                                     - K_R * (r - 1)^2     # штраф за нестехиометрию
                                     - A_MOD * modifier%   # мягкая пластификация CSR
                                     + A_FILL * filler%    # почти незначимый confinement-эффект

    Tg(...) = dibenedetto_tg(alpha_fixed, Tg0, Tg_inf(...), lambda)
              -- наследует Tg0/lambda из src.features.stoichiometry.EPON828_IPDA (Этап 2)

    LSS(Tg, modifier%, filler%) = c0 + c1*(Tg - Tg_ref)
                                   + c2*modifier% - c3*modifier%^2
                                   + c4*filler%   - c5*filler%^2
              -- квадратичные члены по modifier/filler отражают типичный
                 для CSR-модификаторов и наполнителей эффект насыщения/
                 переоптимизации (избыток снижает модуль и когезионную
                 прочность)

Источники шума (заданы в брифе проекта)
------------------------------------------
    - EEW батч-вариация: relative std 2% -> сдвигает фактически
      достигнутый r относительно целевого (массы компонентов фиксированы
      по номинальному EEW, реальная партия сырья отклоняется от него).
    - DSC-погрешность измерения Tg: std 3 C (аддитивный шум поверх
      "истинного" Tg).
    - LSS: типичный разброс лабораторных испытаний на нахлёсточный
      сдвиг (ASSUMED std ~1.5 MPa, порядок величины типичен для
      ASTM D1002-подобных протоколов; не привязан к конкретному
      источнику).
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.features.stoichiometry import (
    RESINS,
    HARDENERS,
    EPON828_IPDA,
    DiBenedettoParams,
    stoichiometric_ratio,
    dibenedetto_tg,
)

# --------------------------------------------------------------------------
# SYNTHETIC / ДОПУЩЕНИЯ -- явно промаркированы, см. docstring выше
# --------------------------------------------------------------------------

TG_INF_STOICH = EPON828_IPDA.tg_inf_c  # 150 C, наследуется из Этапа 2
K_R = 800.0  # C / (unit r)^2 - штраф за нестехиометрию (SYNTHETIC)
A_MOD = 0.4  # C / % modifier - мягкая пластификация CSR (SYNTHETIC)
A_FILL = 0.05  # C / % filler - почти незначимый эффект (SYNTHETIC)
ALPHA_FIXED = 0.95  # степень конверсии, фиксирована для всей RSM-модели

LSS_TG_REF_C = 100.0  # C, точка отсчёта
LSS_C0 = 18.0  # MPa при Tg=Tg_ref, 0% modifier, 0% filler (SYNTHETIC)
LSS_C1 = 0.06  # MPa / C
LSS_C2, LSS_C3 = 0.9, 0.035  # modifier: линейный, квадратичный (насыщение ~13%)
LSS_C4, LSS_C5 = 0.45, 0.012  # filler: линейный, квадратичный (насыщение ~19%)

NOISE_EEW_REL_STD = 0.02  # +-2%, вариация партии сырья (из брифа)
NOISE_TG_STD_C = 3.0  # +-3 C, погрешность DSC (из брифа)
NOISE_LSS_STD_MPA = 1.5  # ASSUMED typical scatter испытаний LSS


def true_tg_inf(r: float, modifier_pct: float, filler_pct: float) -> float:
    """"Истинный" (синтетический) Tg_inf как функция рецептуры."""
    return (
        TG_INF_STOICH
        - K_R * (r - 1.0) ** 2
        - A_MOD * modifier_pct
        + A_FILL * filler_pct
    )


def true_tg(
    r: float,
    modifier_pct: float,
    filler_pct: float,
    alpha: float = ALPHA_FIXED,
) -> float:
    """"Истинный" (синтетический) Tg по ДиБенедетто, с Tg_inf = f(рецептура)."""
    tg_inf = true_tg_inf(r, modifier_pct, filler_pct)
    params = DiBenedettoParams(
        tg0_c=EPON828_IPDA.tg0_c,
        tg_inf_c=tg_inf,
        lam=EPON828_IPDA.lam,
        tg0_source="", lam_source="", tg_inf_source="",
    )
    return dibenedetto_tg(alpha, params)


def true_lss(tg: float, modifier_pct: float, filler_pct: float) -> float:
    """"Истинная" (синтетическая, полуэмпирическая) Lap Shear Strength, МПа."""
    base = LSS_C0 + LSS_C1 * (tg - LSS_TG_REF_C)
    mod_term = LSS_C2 * modifier_pct - LSS_C3 * modifier_pct**2
    fill_term = LSS_C4 * filler_pct - LSS_C5 * filler_pct**2
    return base + mod_term + fill_term


def generate_synthetic_measurements(doe_df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Для каждой точки DOE-матрицы генерирует "синтетическое лабораторное
    измерение" Tg и LSS с физически обоснованным шумом:
      1) батч-вариация EEW (+-2%) -> сдвиг фактически достигнутого r
         (массы зафиксированы по номинальному EEW, партия отклоняется)
      2) погрешность DSC (+-3 C) поверх "истинного" Tg
      3) типичный разброс испытаний LSS (assumed +-1.5 MPa)

    seed фиксирован для воспроизводимости демо (portfolio-показ).
    """
    rng = np.random.default_rng(seed)
    resin = RESINS["epon828"]
    hardener = HARDENERS["ipda"]
    nominal_eew = resin.eew

    rows = []
    for _, row in doe_df.iterrows():
        resin_g = row["resin_g"]
        hardener_g = row["hardener_g"]

        actual_eew = rng.normal(nominal_eew, NOISE_EEW_REL_STD * nominal_eew)
        r_actual = stoichiometric_ratio(resin_g, actual_eew, hardener_g, hardener.ahew)

        tg_true = true_tg(r_actual, row["modifier_pct"], row["filler_pct"])
        tg_measured = tg_true + rng.normal(0.0, NOISE_TG_STD_C)

        lss_true = true_lss(tg_true, row["modifier_pct"], row["filler_pct"])
        lss_measured = lss_true + rng.normal(0.0, NOISE_LSS_STD_MPA)

        rows.append(
            {
                "run_id": row["run_id"],
                "r_coded": row["r_coded"],
                "modifier_coded": row["modifier_coded"],
                "filler_coded": row["filler_coded"],
                "r_target": row["r"],
                "r_actual_batch": round(r_actual, 4),
                "modifier_pct": row["modifier_pct"],
                "filler_pct": row["filler_pct"],
                "Tg_C": round(tg_measured, 2),
                "LSS_MPa": round(lss_measured, 2),
                "is_center_point": row["is_center_point"],
            }
        )

    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# RSM: квадратичная поверхность отклика в КОДИРОВАННЫХ единицах (-1/0/+1)
# -- стандартная практика DoE, снимает проблему разномасштабности линейных
#    и квадратичных членов между r (~1.0) и %modifier/%filler (~0-30)
# --------------------------------------------------------------------------

RSM_FORMULA = (
    "{y} ~ r_coded + modifier_coded + filler_coded "
    "+ I(r_coded**2) + I(modifier_coded**2) + I(filler_coded**2) "
    "+ r_coded:modifier_coded + r_coded:filler_coded + modifier_coded:filler_coded"
)


def fit_rsm(data: pd.DataFrame, response: str):
    """Квадратичная RSM (полная модель второго порядка с попарными
    взаимодействиями) методом OLS. 15 точек BBD -> 10 параметров ->
    5 остаточных степеней свободы (типично для BBD с k=3)."""
    formula = RSM_FORMULA.format(y=response)
    return smf.ols(formula, data=data).fit()


# --------------------------------------------------------------------------
# Desirability Function (Harrington 1965 / Derringer & Suich 1980)
# --------------------------------------------------------------------------


def desirability_larger_is_better(y, y_min: float, y_target: float, s: float = 1.0):
    """
    d=0 при y<=y_min, d=1 при y>=y_target, плавный переход между ними.
    s управляет формой перехода (s=1 - линейно).
    """
    y = np.asarray(y, dtype=float)
    with np.errstate(invalid="ignore"):
        ramp = ((y - y_min) / (y_target - y_min)) ** s
    return np.where(y <= y_min, 0.0, np.where(y >= y_target, 1.0, ramp))


def overall_desirability(*d_arrays):
    """Геометрическое среднее частных желательностей (Harrington)."""
    stacked = np.vstack([np.asarray(d, dtype=float) for d in d_arrays])
    return np.prod(stacked, axis=0) ** (1.0 / stacked.shape[0])


# --------------------------------------------------------------------------
# Grid search по полному факторному пространству (использует ФИТНУТУЮ RSM,
# а не "истинную" синтетическую модель - так это работало бы в реальности,
# когда есть только регрессия по ограниченному числу лабораторных точек)
# --------------------------------------------------------------------------


def build_grid(n_per_factor: int = 50) -> pd.DataFrame:
    """n_per_factor^3 виртуальных рецептур в РЕАЛЬНЫХ единицах +
    кодированные столбцы, нужные для RSM-предсказания."""
    from src.analysis.doe_generator import FACTOR_RANGES

    r_vals = np.linspace(*FACTOR_RANGES["r"], n_per_factor)
    mod_vals = np.linspace(*FACTOR_RANGES["modifier_pct"], n_per_factor)
    fill_vals = np.linspace(*FACTOR_RANGES["filler_pct"], n_per_factor)

    rr, mm, ff = np.meshgrid(r_vals, mod_vals, fill_vals, indexing="ij")
    grid = pd.DataFrame(
        {"r": rr.ravel(), "modifier_pct": mm.ravel(), "filler_pct": ff.ravel()}
    )

    def _encode(x, low, high):
        mid, half = (low + high) / 2.0, (high - low) / 2.0
        return (x - mid) / half

    grid["r_coded"] = _encode(grid["r"], *FACTOR_RANGES["r"])
    grid["modifier_coded"] = _encode(grid["modifier_pct"], *FACTOR_RANGES["modifier_pct"])
    grid["filler_coded"] = _encode(grid["filler_pct"], *FACTOR_RANGES["filler_pct"])
    return grid


def optimize_grid(
    grid: pd.DataFrame,
    tg_model,
    lss_model,
    tg_min: float = 80.0,
    tg_target: float = 120.0,
    lss_min: float = 20.0,
    lss_target: float = 30.0,
) -> pd.DataFrame:
    """Предсказывает Tg/LSS по фитнутым RSM на всей сетке, считает
    Desirability, возвращает таблицу, отсортированную по убыванию D."""
    grid = grid.copy()
    grid["Tg_pred"] = tg_model.predict(grid)
    grid["LSS_pred"] = lss_model.predict(grid)
    grid["d_Tg"] = desirability_larger_is_better(grid["Tg_pred"], tg_min, tg_target)
    grid["d_LSS"] = desirability_larger_is_better(grid["LSS_pred"], lss_min, lss_target)
    grid["D"] = overall_desirability(grid["d_Tg"], grid["d_LSS"])
    return grid.sort_values("D", ascending=False).reset_index(drop=True)


def select_verification_batch(
    ranked_grid: pd.DataFrame, n: int = 3, min_coded_distance: float = 0.3
) -> pd.DataFrame:
    """Жадный отбор n точек с максимальной Desirability, но
    пространственно разнесённых в кодированных единицах - чтобы
    verification batch не оказался тремя почти идентичными рецептурами."""
    coded_cols = ["r_coded", "modifier_coded", "filler_coded"]
    coords = ranked_grid[coded_cols].to_numpy()
    chosen_idx = []
    for i in range(len(ranked_grid)):
        if all(
            np.linalg.norm(coords[i] - coords[j]) >= min_coded_distance
            for j in chosen_idx
        ):
            chosen_idx.append(i)
        if len(chosen_idx) == n:
            break
    return ranked_grid.iloc[chosen_idx].reset_index(drop=True)
