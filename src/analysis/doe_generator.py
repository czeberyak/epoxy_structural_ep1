"""
src/analysis/doe_generator.py

Генерация матрицы планирования эксперимента Box-Behnken (BBD) для
скрининга рецептур 2K EP клея по трём факторам.

Факторы и обоснование диапазонов
---------------------------------
    r             [0.85, 1.15]  - стехиометрический коэффициент.
                                  Технологический коридор для 2K EP:
                                  за пределами резко падает либо Tg
                                  (r<0.85 - избыток эпоксида), либо
                                  химстойкость/риск коррозии на
                                  алюминии (r>1.15 - избыток амина).
    modifier_pct  [0, 20] масс.% - core-shell rubber (модификатор
                                  ударной вязкости). Выше ~20-25%
                                  обычно теряется прирост Tg/жёсткости
                                  непропорционально росту ударной
                                  вязкости.
    filler_pct    [0, 30] масс.% - минеральный наполнитель. Верхняя
                                  граница - до резкого роста вязкости
                                  смеси, критичного для нанесения.

Дизайн: классический Box-Behnken для k=3 факторов - 12 "рёберных" точек
(середины рёбер куба фактор. пространства) + 3 центральные точки =
15 виртуальных экспериментов.

ВАЖНО: pyDOE2 несовместим с Python >=3.12 (использует удалённый в 3.12
модуль стандартной библиотеки `imp`). Используется pyDOE3 - активно
поддерживаемый форк с идентичным API (см. requirements.txt).

Каждой точке дизайна дополнительно присвоена расчётная граммовка на
100 г смеси (Epon 828 + IPDA, см. src/features/stoichiometry.py) - это
не финальные лабораторные навески, а первичная связка "фактор -> рецепт"
для удобства планирования замесов.
"""

import sys
from pathlib import Path

# Позволяет запускать файл напрямую (`python src/analysis/doe_generator.py`,
# как это делает `make run-doe`) и одновременно импортировать его как
# часть пакета `src` из ноутбуков (`from src.analysis.doe_generator import ...`).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from pyDOE3 import bbdesign

from src.features.stoichiometry import RESINS, HARDENERS, formulation_per_100g

FACTOR_RANGES = {
    "r": (0.85, 1.15),
    "modifier_pct": (0.0, 20.0),
    "filler_pct": (0.0, 30.0),
}

FACTOR_ORDER = ["r", "modifier_pct", "filler_pct"]


def _decode(coded_value: float, low: float, high: float) -> float:
    """Кодированное значение -1/0/+1 -> реальное значение фактора
    (линейная интерполяция вокруг центра диапазона)."""
    mid = (low + high) / 2.0
    half_range = (high - low) / 2.0
    return mid + coded_value * half_range


def generate_bbd_matrix(
    center_points: int = 3,
    resin_key: str = "epon828",
    hardener_key: str = "ipda",
) -> pd.DataFrame:
    """Строит Box-Behnken матрицу по FACTOR_RANGES и добавляет расчётную
    граммовку на 100 г смеси для каждой точки эксперимента."""
    coded = bbdesign(len(FACTOR_ORDER), center=center_points)

    resin = RESINS[resin_key]
    hardener = HARDENERS[hardener_key]

    rows = []
    for run_id, coded_row in enumerate(coded, start=1):
        real_values = {
            factor: _decode(c, *FACTOR_RANGES[factor])
            for factor, c in zip(FACTOR_ORDER, coded_row)
        }
        formulation = formulation_per_100g(
            resin_eew=resin.eew,
            hardener_ahew=hardener.ahew,
            r=real_values["r"],
            modifier_pct=real_values["modifier_pct"],
            filler_pct=real_values["filler_pct"],
        )
        rows.append(
            {
                "run_id": run_id,
                "r_coded": coded_row[0],
                "modifier_coded": coded_row[1],
                "filler_coded": coded_row[2],
                "r": round(real_values["r"], 4),
                "modifier_pct": round(real_values["modifier_pct"], 2),
                "filler_pct": round(real_values["filler_pct"], 2),
                **formulation,
                "is_center_point": bool(np.all(coded_row == 0)),
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = generate_bbd_matrix(center_points=3)
    out_path = _PROJECT_ROOT / "reports" / "doe_bbd_matrix.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Сохранено {len(df)} экспериментов -> {out_path}")
    print(df.to_string(index=False))
