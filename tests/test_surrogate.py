"""
Юнит-тесты суррогатной модели (src/models/surrogate.py).
Запуск: make test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from src.analysis.doe_generator import generate_bbd_matrix
from src.models.surrogate import (
    true_tg,
    true_lss,
    generate_synthetic_measurements,
    fit_rsm,
    desirability_larger_is_better,
    overall_desirability,
    build_grid,
    optimize_grid,
    select_verification_batch,
)


def test_true_tg_peaks_at_stoichiometric_ratio():
    """Синтетическая модель должна давать максимальный Tg_inf-вклад
    именно при r=1.0 (симметричный штраф (r-1)^2)."""
    tg_stoich = true_tg(1.0, 10.0, 15.0)
    tg_lean = true_tg(0.85, 10.0, 15.0)
    tg_rich = true_tg(1.15, 10.0, 15.0)
    assert tg_stoich > tg_lean
    assert tg_stoich > tg_rich


def test_true_lss_increases_with_modifier_up_to_saturation():
    """LSS должен расти с ростом модификатора в начале диапазона
    (до точки насыщения ~13%, заложенной в коэффициентах)."""
    tg_ref = 130.0
    lss_0 = true_lss(tg_ref, 0.0, 15.0)
    lss_10 = true_lss(tg_ref, 10.0, 15.0)
    assert lss_10 > lss_0


def test_generate_synthetic_measurements_reproducible_with_seed():
    doe_df = generate_bbd_matrix(center_points=3)
    df1 = generate_synthetic_measurements(doe_df, seed=42)
    df2 = generate_synthetic_measurements(doe_df, seed=42)
    assert np.allclose(df1["Tg_C"], df2["Tg_C"])
    assert np.allclose(df1["LSS_MPa"], df2["LSS_MPa"])


def test_generate_synthetic_measurements_different_seed_differs():
    doe_df = generate_bbd_matrix(center_points=3)
    df1 = generate_synthetic_measurements(doe_df, seed=1)
    df2 = generate_synthetic_measurements(doe_df, seed=2)
    assert not np.allclose(df1["Tg_C"], df2["Tg_C"])


def test_fit_rsm_runs_and_returns_reasonable_r2():
    doe_df = generate_bbd_matrix(center_points=3)
    lab_df = generate_synthetic_measurements(doe_df, seed=42)
    tg_model = fit_rsm(lab_df, "Tg_C")
    assert 0.0 <= tg_model.rsquared <= 1.0
    # 15 точек, 10 параметров полной квадратичной модели -> 5 ост. степеней свободы
    assert tg_model.df_resid == 5


def test_desirability_boundaries():
    assert desirability_larger_is_better(70.0, 80.0, 120.0) == 0.0
    assert desirability_larger_is_better(120.0, 80.0, 120.0) == 1.0
    assert desirability_larger_is_better(150.0, 80.0, 120.0) == 1.0
    mid = desirability_larger_is_better(100.0, 80.0, 120.0)
    assert 0.0 < mid < 1.0


def test_overall_desirability_is_zero_if_any_component_zero():
    d = overall_desirability(np.array([0.0]), np.array([0.9]))
    assert d[0] == pytest.approx(0.0)


def test_build_grid_size_and_bounds():
    grid = build_grid(n_per_factor=10)
    assert len(grid) == 10**3
    assert grid["r"].min() == pytest.approx(0.85)
    assert grid["r"].max() == pytest.approx(1.15)


def test_optimize_grid_and_verification_batch_pipeline():
    doe_df = generate_bbd_matrix(center_points=3)
    lab_df = generate_synthetic_measurements(doe_df, seed=42)
    tg_model = fit_rsm(lab_df, "Tg_C")
    lss_model = fit_rsm(lab_df, "LSS_MPa")
    grid = build_grid(n_per_factor=10)
    ranked = optimize_grid(grid, tg_model, lss_model)

    # Отсортировано по убыванию Desirability
    assert (ranked["D"].diff().dropna() <= 1e-9).all()

    vbatch = select_verification_batch(ranked, n=3, min_coded_distance=0.2)
    assert len(vbatch) <= 3
