"""
scripts/generate_lab_dataset.py

Генерирует синтетические "лабораторные измерения" Tg/LSS для точек
Box-Behnken матрицы (reports/doe_bbd_matrix.csv). Физическая модель и
источники шума - см. src/models/surrogate.py.

Запуск:  python scripts/generate_lab_dataset.py
Требует: reports/doe_bbd_matrix.csv (создаётся `make run-doe`)
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from src.models.surrogate import generate_synthetic_measurements

if __name__ == "__main__":
    doe_path = _PROJECT_ROOT / "reports" / "doe_bbd_matrix.csv"
    if not doe_path.exists():
        raise FileNotFoundError(
            f"{doe_path} не найден - сначала запустите `make run-doe`"
        )

    doe_df = pd.read_csv(doe_path)
    synthetic_df = generate_synthetic_measurements(doe_df, seed=42)

    out_path = _PROJECT_ROOT / "reports" / "synthetic_lab_measurements.csv"
    synthetic_df.to_csv(out_path, index=False)
    print(f"Сохранено {len(synthetic_df)} синтетических измерений -> {out_path}")
    print(synthetic_df.to_string(index=False))
