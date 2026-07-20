"""
src/data_collection/parser.py

Каскадный парсер TDS конкурентов (Henkel, 3M, Sika) - извлечение
физических/эксплуатационных констант из PDF-спецификаций структурных
эпоксидных клеев в структурированный формат для конкурентного
бенчмаркинга.

СТАТУС ЭТОГО МОДУЛЯ (честно, по аналогии с Этапами 2-3)
-----------------------------------------------------------
- Скачивание и текстовая экстракция PDF (`extract_pdf_text`) - реальный,
  рабочий код (pdfplumber).
- Валидация (`src/data_collection/validator.py`) - реальный, рабочий код.
- Каскадная LLM-экстракция (`cascade_extract`) - архитектура и
  оркестрация РЕАЛЬНЫЕ и протестированы (см. tests/test_parser.py) с
  подставным (mock) LLM-клиентом.
- `GeminiExtractionClient` - реальный клиент для Gemini API (реальный
  синтаксис google-generativeai), но НЕ был выполнен вживую в этой
  сессии: у среды разработки, где собирался этот код, нет сетевого
  доступа к generativelanguage.googleapis.com и нет GEMINI_API_KEY.
  Требует переменную окружения GEMINI_API_KEY и обычный интернет-доступ
  при запуске на вашей машине.
- `data/01_raw/competitor_tds_reference.json` - 3 записи (Henkel EA 9466,
  3M DP490, Sika SikaPower-1277) с полями, извлечёнными ВРУЧНУЮ Claude
  из реальных PDF по прямым ссылкам производителей 19.07.2026 (см.
  extraction_method="manual_reference_claude_2026-07-19" в каждой
  записи) - это не автоматический прогон Gemini, а curated
  reference-датасет для (а) проверки схемы экстракции и (б) первичного
  конкурентного бенчмаркинга, пока живой LLM-пайплайн не запущен на
  вашей машине с реальным ключом.

Архитектура "каскада"
-----------------------
    PDF -> extract_pdf_text() -> cascade_extract():
        1) первая попытка: полный промпт-запрос всех полей схемы
        2) если валидатор находит проблемы/пропуски - повторный запрос,
           сфокусированный только на недостающих/невалидных полях
           (до max_retries раз)
        3) если после max_retries остаются проблемы - запись помечается
           needs_manual_review=True, не отбрасывается молча
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable, Optional

from src.data_collection.validator import validate_tds_record


# --------------------------------------------------------------------------
# Схема извлекаемой записи
# --------------------------------------------------------------------------

TDS_EXTRACTION_SCHEMA = {
    "manufacturer": "str: производитель (Henkel / 3M / Sika / ...)",
    "product_name": "str: торговое название продукта",
    "chemical_base": "str: 'Epoxy/Amine' и т.п., если указано",
    "mix_ratio": "str: в формате 'A:B' (по объёму или весу - см. notes)",
    "density_g_cm3": "float|null: плотность смешанного состава, г/см3",
    "viscosity_pa_s": "float|null: вязкость смешанного состава или базового компонента, Па*с",
    "tg_c": "float|null: температура стеклования отверждённого состава, °C",
    "lap_shear_mpa": "float|null: прочность на сдвиг внахлёст (лучшее доступное значение), МПа",
    "lap_shear_substrate": "str|null: субстрат, на котором получено lap_shear_mpa",
    "elongation_pct": "float|null: относительное удлинение при разрыве, %",
    "shore_d": "float|null: твёрдость по Шору D",
    "cure_condition_notes": "str|null: условия отверждения для приведённых cured-свойств",
}


@dataclass
class CompetitorTDSRecord:
    manufacturer: str
    product_name: str
    source_url: str
    extraction_method: str
    chemical_base: Optional[str] = None
    mix_ratio: Optional[str] = None
    density_g_cm3: Optional[float] = None
    viscosity_pa_s: Optional[float] = None
    tg_c: Optional[float] = None
    lap_shear_mpa: Optional[float] = None
    lap_shear_substrate: Optional[str] = None
    elongation_pct: Optional[float] = None
    shore_d: Optional[float] = None
    cure_condition_notes: Optional[str] = None
    needs_manual_review: bool = False
    validation_issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def fields_found_count(self) -> int:
        """Сколько полей схемы (кроме служебных) реально заполнено -
        метрика полноты извлечения для данного документа."""
        service_fields = {
            "manufacturer", "product_name", "source_url", "extraction_method",
            "needs_manual_review", "validation_issues",
        }
        return sum(
            1 for k, v in self.to_dict().items()
            if k not in service_fields and v is not None
        )


# --------------------------------------------------------------------------
# PDF -> текст (реальная, рабочая часть пайплайна)
# --------------------------------------------------------------------------


def extract_pdf_text(pdf_path: str) -> str:
    """Извлекает текст из локального PDF-файла через pdfplumber.

    Для PDF, уже полученных через web_fetch (как в этой сессии), этот
    шаг не нужен - текст уже в руках; функция здесь для случая, когда
    PDF-файлы конкурентов лежат локально (data/01_raw/*.pdf)."""
    import pdfplumber

    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return "\n".join(text_parts)


# --------------------------------------------------------------------------
# LLM-клиент: абстракция + реальная (но не исполненная здесь) реализация
# --------------------------------------------------------------------------


class LLMClient:
    """Протокол LLM-клиента для каскадной экстракции. extract() должен
    вернуть dict с ключами из TDS_EXTRACTION_SCHEMA (None для не найденных
    полей), не выбрасывать исключение при частичном результате."""

    def extract(self, text: str, fields_to_extract: list[str]) -> dict:
        raise NotImplementedError


class GeminiExtractionClient(LLMClient):
    """
    Реальный клиент для Gemini API (см. стек проекта: Gemini API,
    OpenRouter). Требует `pip install google-generativeai` и переменную
    окружения GEMINI_API_KEY.

    НЕ выполнялся вживую в этой сессии - нет сетевого доступа к
    generativelanguage.googleapis.com из песочницы, где собирался этот
    код. Синтаксис вызова API корректен и готов к использованию на
    вашей машине.
    """

    def __init__(self, model: str = "gemini-2.5-flash", api_key_env: str = "GEMINI_API_KEY"):
        import os

        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise RuntimeError(
                f"Переменная окружения {api_key_env} не установлена - "
                "GeminiExtractionClient требует реальный API-ключ."
            )
        self.model_name = model

    def extract(self, text: str, fields_to_extract: list[str]) -> dict:
        import google.generativeai as genai

        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model_name)

        schema_hint = "\n".join(
            f"- {f}: {TDS_EXTRACTION_SCHEMA.get(f, 'см. схему')}" for f in fields_to_extract
        )
        prompt = (
            "Ты извлекаешь физико-химические константы из технического "
            "описания (TDS) промышленного клея. Верни СТРОГО валидный JSON "
            "с ключами (используй null, если значение не найдено в тексте, "
            "НЕ придумывай значения):\n"
            f"{schema_hint}\n\n"
            f"ТЕКСТ TDS:\n{text[:15000]}\n\n"
            "Ответь только JSON, без markdown-обрамления."
        )
        response = model.generate_content(prompt)
        cleaned = response.text.strip().removeprefix("```json").removesuffix("```").strip()
        return json.loads(cleaned)


class MockLLMClient(LLMClient):
    """Подставной клиент для тестирования/демонстрации оркестрации
    каскада без реального API. Отдаёт заранее заданные "ответы модели"
    по product_name - используется в tests/test_parser.py и в
    01_tds_patent_parser.ipynb для проверки cascade_extract() без
    сетевого вызова."""

    def __init__(self, canned_responses: dict[str, dict]):
        self.canned_responses = canned_responses
        self.call_count = 0

    def extract(self, text: str, fields_to_extract: list[str]) -> dict:
        self.call_count += 1
        for key, response in self.canned_responses.items():
            if key in text:
                return {k: response.get(k) for k in fields_to_extract}
        return {k: None for k in fields_to_extract}


# --------------------------------------------------------------------------
# Каскадная оркестрация
# --------------------------------------------------------------------------


def cascade_extract(
    text: str,
    manufacturer: str,
    product_name: str,
    source_url: str,
    llm_client: LLMClient,
    max_retries: int = 2,
) -> CompetitorTDSRecord:
    """
    1) первый проход - запрос всех полей схемы
    2) если validate_tds_record находит проблемы - до max_retries
       повторных запросов, сфокусированных на проблемных полях
    3) если после max_retries остаются "жёсткие" проблемы - запись
       помечается needs_manual_review=True (не отбрасывается)
    """
    all_fields = [k for k in TDS_EXTRACTION_SCHEMA if k not in ("manufacturer", "product_name")]

    extracted = llm_client.extract(text, all_fields)
    record = CompetitorTDSRecord(
        manufacturer=manufacturer,
        product_name=product_name,
        source_url=source_url,
        extraction_method="cascade_llm",
        **{k: v for k, v in extracted.items() if k in CompetitorTDSRecord.__dataclass_fields__},
    )

    for attempt in range(max_retries):
        result = validate_tds_record(record.to_dict())
        if result.is_valid:
            record.validation_issues = []
            break

        hard_fields = [
            f for f in all_fields
            if getattr(record, f, None) is None and f in ("tg_c", "lap_shear_mpa", "mix_ratio")
        ]
        if not hard_fields:
            record.validation_issues = result.issues
            break

        retry_extracted = llm_client.extract(text, hard_fields)
        for k, v in retry_extracted.items():
            if v is not None:
                setattr(record, k, v)
        record.validation_issues = result.issues
    else:
        pass

    final_check = validate_tds_record(record.to_dict())
    record.needs_manual_review = not final_check.is_valid
    record.validation_issues = final_check.issues
    return record


# --------------------------------------------------------------------------
# Загрузка reference-датасета (см. docstring модуля)
# --------------------------------------------------------------------------


def load_reference_dataset(path: Optional[str] = None) -> list[dict]:
    if path is None:
        path = str(
            Path(__file__).resolve().parents[2] / "data" / "01_raw" / "competitor_tds_reference.json"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)
