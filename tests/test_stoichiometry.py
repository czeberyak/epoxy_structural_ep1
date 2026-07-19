"""
Юнит-тесты физико-химического калькулятора (src/features/stoichiometry.py).

Запуск: make test   (эквивалент `pytest tests/`)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.features.stoichiometry import (
    RESINS,
    HARDENERS,
    EPON828_IPDA,
    stoichiometric_ratio,
    hardener_mass_for_ratio,
    formulation_per_100g,
    dibenedetto_tg,
)


def test_stoichiometric_ratio_matches_hardener_mass_for_ratio():
    """hardener_mass_for_ratio и stoichiometric_ratio должны быть
    взаимно обратны."""
    resin_eew = 190.0
    hardener_ahew = 43.0
    h_mass = hardener_mass_for_ratio(100.0, resin_eew, hardener_ahew, r=1.0)
    r = stoichiometric_ratio(100.0, resin_eew, h_mass, hardener_ahew)
    assert r == pytest.approx(1.0, abs=1e-9)


def test_stoichiometric_ratio_rejects_non_positive_inputs():
    with pytest.raises(ValueError):
        stoichiometric_ratio(0.0, 190.0, 10.0, 43.0)
    with pytest.raises(ValueError):
        stoichiometric_ratio(100.0, 190.0, 10.0, -1.0)


def test_dibenedetto_full_cure_equals_tg_inf():
    assert dibenedetto_tg(1.0, EPON828_IPDA) == pytest.approx(EPON828_IPDA.tg_inf_c)


def test_dibenedetto_uncured_equals_tg0():
    assert dibenedetto_tg(0.0, EPON828_IPDA) == pytest.approx(EPON828_IPDA.tg0_c)


def test_dibenedetto_monotonic_in_alpha():
    """Tg должен монотонно расти с ростом степени конверсии."""
    alphas = [0.0, 0.3, 0.6, 0.9, 1.0]
    tgs = [dibenedetto_tg(a, EPON828_IPDA) for a in alphas]
    assert all(tgs[i] < tgs[i + 1] for i in range(len(tgs) - 1))


def test_dibenedetto_rejects_out_of_range_alpha():
    with pytest.raises(ValueError):
        dibenedetto_tg(1.5, EPON828_IPDA)
    with pytest.raises(ValueError):
        dibenedetto_tg(-0.1, EPON828_IPDA)


def test_epon828_ipda_validation_checkpoint():
    """Ключевая валидация из брифа проекта: Epon828 + IPDA, r=1.0,
    alpha=0.95 -> Tg в диапазоне 130-140 C (открытая литература)."""
    tg = dibenedetto_tg(0.95, EPON828_IPDA)
    assert 130.0 <= tg <= 140.0


def test_formulation_per_100g_mass_balance():
    f = formulation_per_100g(
        resin_eew=RESINS["epon828"].eew,
        hardener_ahew=HARDENERS["ipda"].ahew,
        r=1.0,
        modifier_pct=10.0,
        filler_pct=15.0,
    )
    assert f["total_g"] == pytest.approx(100.0, abs=1e-6)
    assert f["r_check"] == pytest.approx(1.0, abs=1e-3)


def test_formulation_per_100g_r_check_matches_requested_r():
    for r in (0.85, 1.0, 1.15):
        f = formulation_per_100g(
            resin_eew=RESINS["epon828"].eew,
            hardener_ahew=HARDENERS["ipda"].ahew,
            r=r,
            modifier_pct=5.0,
            filler_pct=10.0,
        )
        assert f["r_check"] == pytest.approx(r, abs=1e-3)


def test_formulation_rejects_invalid_filler_modifier_sum():
    with pytest.raises(ValueError):
        formulation_per_100g(190.0, 43.0, r=1.0, modifier_pct=60.0, filler_pct=50.0)
