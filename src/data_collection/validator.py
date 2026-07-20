"""
src/data_collection/validator.py

Физико-химические валидаторы для данных, извлечённых парсером
конкурентных TDS (src/data_collection/parser.py). Задача - поймать
явно неправдоподобные значения ДО того, как они попадут в сравнительные
таблицы (единицы измерения перепутаны LLM-экстрактором, OCR-артефакт,
галлюцинированное число и т.п.).

Диапазоны ниже - инженерные границы правдоподобия для 2K EP
структурных клеев, а не строгие физические пределы.
"""

from dataclasses import dataclass, field


@dataclass
class ValidationResult:
    is_valid: bool
    issues: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.is_valid


# Диапазоны правдоподобия для 2K EP структурных клеев (инженерная оценка)
PLAUSIBLE_RANGES = {
    "tg_c": (-40.0, 250.0),
    "lap_shear_mpa": (0.1, 80.0),
    "density_g_cm3": (0.5, 3.0),
    "viscosity_pa_s": (0.001, 2000.0),
    "elongation_pct": (0.0, 300.0),
    "shore_d": (0.0, 100.0),
    "cure_time_h": (0.0, 24 * 60),  # до ~2 месяцев на случай heat-cure-only систем
}


def validate_numeric_field(name: str, value: float | None) -> ValidationResult:
    """Проверяет одно числовое поле против PLAUSIBLE_RANGES."""
    if value is None:
        return ValidationResult(True, [])  # отсутствие поля - не ошибка валидатора
    if name not in PLAUSIBLE_RANGES:
        return ValidationResult(True, [f"нет диапазона правдоподобия для '{name}', пропущено"])

    low, high = PLAUSIBLE_RANGES[name]
    if not (low <= value <= high):
        return ValidationResult(
            False, [f"{name}={value} вне диапазона правдоподобия [{low}, {high}]"]
        )
    return ValidationResult(True, [])


def validate_mix_ratio(ratio_str: str | None) -> ValidationResult:
    """Проверяет, что строка вида '2:1' или '100:50' парсится в два
    положительных числа."""
    if ratio_str is None:
        return ValidationResult(True, [])
    parts = ratio_str.replace(" ", "").split(":")
    if len(parts) != 2:
        return ValidationResult(False, [f"mix_ratio '{ratio_str}' не в формате 'A:B'"])
    try:
        a, b = float(parts[0]), float(parts[1])
    except ValueError:
        return ValidationResult(False, [f"mix_ratio '{ratio_str}' содержит нечисловые части"])
    if a <= 0 or b <= 0:
        return ValidationResult(False, [f"mix_ratio '{ratio_str}' содержит неположительные части"])
    return ValidationResult(True, [])


def validate_tds_record(record: dict) -> ValidationResult:
    """Валидирует извлечённую запись TDS целиком, агрегируя проблемы по
    всем известным полям."""
    issues: list[str] = []

    field_map = {
        "tg_c": "tg_c",
        "lap_shear_mpa": "lap_shear_mpa",
        "density_g_cm3": "density_g_cm3",
        "elongation_pct": "elongation_pct",
        "shore_d": "shore_d",
    }
    for record_key, range_key in field_map.items():
        result = validate_numeric_field(range_key, record.get(record_key))
        issues.extend(result.issues)

    mix_result = validate_mix_ratio(record.get("mix_ratio"))
    issues.extend(mix_result.issues)

    if not record.get("source_url"):
        issues.append("нет source_url - запись без источника не проходит iron rule проекта")

    # is_valid: считаем невалидной только при "жёстких" нарушениях диапазона
    # или отсутствии источника; предупреждения о непокрытых полях не блокируют
    hard_issues = [
        i for i in issues
        if "вне диапазона" in i or "source_url" in i or "не в формате" in i
        or "неположительные" in i or "нечисловые" in i
    ]
    return ValidationResult(is_valid=(len(hard_issues) == 0), issues=issues)
