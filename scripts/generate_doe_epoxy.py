# scripts/generate_doe_epoxy.py
import pandas as pd
from pyDOE2 import bbd
import numpy as np

def generate_epoxy_bbd():
    """
    Генерация Box-Behnken Design для 2К эпоксидного клея.
    Факторы:
    X1: r-ratio (0.85 - 1.05)
    X2: % CTBN rubber modifier (0 - 15 phr) - влияет на Peel Strength
    X3: Post-Cure Temperature (80 - 160 °C) - влияет на Tg
    """
    design = bbd(3, center=(4,)) # 4 центральные точки для оценки чистой ошибки
    
    # Маппинг кодированных значений в физические
    mapping = {
        0: {'low': 0.85, 'mid': 0.95, 'high': 1.05},  # r-ratio
        1: {'low': 0.0,  'mid': 7.5,  'high': 15.0},  # CTBN (phr)
        2: {'low': 80.0, 'mid': 120.0,'high': 160.0}   # Post-Cure Temp (°C)
    }
    
    df = pd.DataFrame(design, columns=['r_ratio', 'ctbn_phr', 'post_cure_temp'])
    for i, col in enumerate(df.columns):
        df[col] = df[col].map({-1: mapping[i]['low'], 0: mapping[i]['mid'], 1: mapping[i]['high']})
        
    # 🛑 ФИЗИЧЕСКИЙ ВАЛИДАТОР (Constraint)
    # Если CTBN > 10 phr, а температура низкая (<100°C), каучук не успеет 
    # сформировать доменную структуру (фазовое расслоение) -> плохая ударная вязкость.
    df['phase_separation_risk'] = np.where(
        (df['ctbn_phr'] > 10.0) & (df['post_cure_temp'] < 100.0), 
        'HIGH_RISK', 'OK'
    )
    
    # Расчет целевых метрик (Синтетические baseline-прогнозы для планирования)
    # Tg сильно зависит от Post-Cure и r-ratio
    df['est_tg_c'] = 80 + (df['post_cure_temp'] - 80) * 0.6 - (df['ctbn_phr'] * 1.5) 
    # Lap Shear падает при высоком CTBN и низком r-ratio
    df['est_lap_shear_mpa'] = 25.0 - (df['ctbn_phr'] * 0.4) + (df['r_ratio'] * 5.0) 
    
    df.to_csv('reports/doe_epoxy_bbd_matrix.csv', index=False)
    print("✅ DOE Matrix generated: 16 runs ready for lab synthesis.")
    print(df[['r_ratio', 'ctbn_phr', 'post_cure_temp', 'phase_separation_risk']].head())

if __name__ == "__main__":
    generate_epoxy_bbd()