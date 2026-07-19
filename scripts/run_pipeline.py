"""
scripts/run_pipeline.py

Полный сквозной пайплайн Этапа 2-3:
  DOE (Box-Behnken) -> синтетические лабораторные измерения ->
  квадратичная RSM (Tg, LSS) -> Desirability-оптимизация (grid search
  125k виртуальных рецептур) -> Verification Batch.

Запуск: make run-pipeline   (или python scripts/run_pipeline.py)
"""

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd

from src.analysis.doe_generator import generate_bbd_matrix
from src.features.stoichiometry import RESINS, HARDENERS, formulation_per_100g
from src.models.surrogate import (
    generate_synthetic_measurements,
    fit_rsm,
    build_grid,
    optimize_grid,
    select_verification_batch,
)


def main():
    reports_dir = _PROJECT_ROOT / "reports"
    processed_dir = _PROJECT_ROOT / "data" / "03_processed"
    reports_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Box-Behnken DOE...")
    doe_df = generate_bbd_matrix(center_points=3)
    doe_df.to_csv(reports_dir / "doe_bbd_matrix.csv", index=False)
    print(f"      {len(doe_df)} экспериментов -> reports/doe_bbd_matrix.csv")

    print("[2/5] Синтетические лабораторные измерения (physically-motivated noise)...")
    lab_df = generate_synthetic_measurements(doe_df, seed=42)
    lab_df.to_csv(reports_dir / "synthetic_lab_measurements.csv", index=False)
    print(f"      -> reports/synthetic_lab_measurements.csv")

    print("[3/5] Квадратичная RSM (Tg, LSS), кодированные единицы...")
    tg_model = fit_rsm(lab_df, "Tg_C")
    lss_model = fit_rsm(lab_df, "LSS_MPa")
    tg_model.save(str(processed_dir / "rsm_tg_model.pickle"))
    lss_model.save(str(processed_dir / "rsm_lss_model.pickle"))
    print(f"      Tg  R2={tg_model.rsquared:.3f}  adj.R2={tg_model.rsquared_adj:.3f}")
    print(f"      LSS R2={lss_model.rsquared:.3f}  adj.R2={lss_model.rsquared_adj:.3f}")
    print(f"      -> data/03_processed/rsm_{{tg,lss}}_model.pickle")

    print("[4/5] Grid search (50x50x50 = 125 000 виртуальных рецептур) + Desirability...")
    grid = build_grid(n_per_factor=50)
    ranked = optimize_grid(grid, tg_model, lss_model)
    ranked.to_csv(reports_dir / "grid_search_ranked.csv", index=False)
    best = ranked.iloc[0]
    print(
        f"      Оптимум: r={best.r:.3f}, modifier={best.modifier_pct:.1f}%, "
        f"filler={best.filler_pct:.1f}% -> D={best.D:.3f} "
        f"(Tg_pred={best.Tg_pred:.1f}C, LSS_pred={best.LSS_pred:.1f}MPa)"
    )

    print("[5/5] Verification Batch (3 разнесённые high-desirability точки)...")
    vbatch = select_verification_batch(ranked, n=3)
    formulations = []
    for _, row in vbatch.iterrows():
        f = formulation_per_100g(
            RESINS["epon828"].eew,
            HARDENERS["ipda"].ahew,
            row.r,
            row.modifier_pct,
            row.filler_pct,
        )
        formulations.append({**row.to_dict(), **f})
    vbatch_df = pd.DataFrame(formulations)
    vbatch_df.to_csv(reports_dir / "verification_batch.csv", index=False)
    print(
        vbatch_df[
            ["r", "modifier_pct", "filler_pct", "Tg_pred", "LSS_pred", "D", "resin_g", "hardener_g"]
        ].to_string(index=False)
    )

    print("\nПайплайн завершён без ошибок.")


if __name__ == "__main__":
    main()
