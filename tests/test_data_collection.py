"""
Юнит-тесты парсера конкурентных TDS и патентного ландшафт-модуля
(src/data_collection/). Запуск: make test
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest

from src.data_collection.validator import (
    validate_numeric_field,
    validate_mix_ratio,
    validate_tds_record,
)
from src.data_collection.parser import (
    load_reference_dataset,
    cascade_extract,
    MockLLMClient,
)
from src.data_collection.patent_analyzer import (
    load_patent_landscape,
    summarize_by_theme,
    summarize_by_assignee,
    FTO_DISCLAIMER,
)


# --- validator.py ----------------------------------------------------------

def test_validate_numeric_field_in_range():
    assert validate_numeric_field("tg_c", 90.0).is_valid


def test_validate_numeric_field_out_of_range():
    result = validate_numeric_field("tg_c", 900.0)
    assert not result.is_valid
    assert "вне диапазона" in result.issues[0]


def test_validate_numeric_field_none_is_ok():
    assert validate_numeric_field("tg_c", None).is_valid


def test_validate_mix_ratio_valid():
    assert validate_mix_ratio("2:1").is_valid
    assert validate_mix_ratio("100:50").is_valid


def test_validate_mix_ratio_invalid_format():
    assert not validate_mix_ratio("2-1").is_valid
    assert not validate_mix_ratio("2:1:1").is_valid


def test_validate_tds_record_requires_source_url():
    record = {"tg_c": 90.0, "lap_shear_mpa": 25.0, "mix_ratio": "2:1"}
    result = validate_tds_record(record)
    assert not result.is_valid
    assert any("source_url" in issue for issue in result.issues)


# --- parser.py: reference dataset ------------------------------------------

def test_reference_dataset_all_records_pass_validation():
    """Ключевая проверка: 3 вручную извлечённые конкурентные записи
    (Henkel EA9466, 3M DP490, Sika SikaPower-1277) должны проходить
    те же валидаторы, что и автоматический пайплайн."""
    data = load_reference_dataset()
    assert len(data["records"]) == 3
    for record in data["records"]:
        result = validate_tds_record(record)
        # needs_manual_review=True (3M, т.к. tg_c не раскрыт) не значит invalid -
        # отсутствие поля не является "жёсткой" проблемой валидатора
        assert result.is_valid, f"{record['product_name']}: {result.issues}"


def test_reference_dataset_has_real_source_urls():
    data = load_reference_dataset()
    for record in data["records"]:
        assert record["source_url"].startswith("https://")
        assert "extraction_method" in record


# --- parser.py: cascade orchestration (MockLLMClient, без сети) -----------

def test_cascade_extract_success_single_call():
    mock = MockLLMClient(canned_responses={
        "TESTPRODUCT": {"tg_c": 95.0, "lap_shear_mpa": 22.0, "mix_ratio": "2:1"},
    })
    record = cascade_extract(
        text="TDS for TESTPRODUCT epoxy adhesive",
        manufacturer="Test", product_name="TESTPRODUCT",
        source_url="https://example.com/test.pdf",
        llm_client=mock,
    )
    assert record.tg_c == 95.0
    assert not record.needs_manual_review
    assert mock.call_count == 1


def test_cascade_extract_flags_manual_review_when_data_missing():
    mock = MockLLMClient(canned_responses={})
    record = cascade_extract(
        text="unrelated text",
        manufacturer="Unknown", product_name="X",
        source_url="",  # намеренно без источника
        llm_client=mock, max_retries=2,
    )
    assert record.needs_manual_review
    assert mock.call_count == 1 + 2  # первая попытка + max_retries


def test_cascade_extract_retries_only_up_to_max_retries():
    mock = MockLLMClient(canned_responses={})
    cascade_extract(
        text="x", manufacturer="A", product_name="B", source_url="https://x.com",
        llm_client=mock, max_retries=0,
    )
    assert mock.call_count == 1  # без ретраев


# --- patent_analyzer.py -----------------------------------------------------

def test_patent_landscape_loads_and_has_real_urls():
    landscape = load_patent_landscape()
    assert len(landscape["patents"]) >= 5
    for p in landscape["patents"]:
        assert p["url"].startswith("https://")
        assert p["patent_number"]


def test_patent_landscape_covers_all_three_target_assignees():
    """Роудмап явно называет Henkel/3M/Sika - проверяем, что все три
    представлены в найденном ландшафте, а не только один-два."""
    landscape = load_patent_landscape()
    assignees = {p["assignee"] for p in landscape["patents"]}
    assert any("Henkel" in a for a in assignees)
    assert any("3M" in a for a in assignees)
    assert any("Sika" in a for a in assignees)


def test_summarize_by_theme_groups_correctly():
    by_theme = summarize_by_theme()
    assert "core_shell_rubber_toughening" in by_theme
    assert len(by_theme["core_shell_rubber_toughening"]) >= 1


def test_summarize_by_assignee_groups_correctly():
    by_assignee = summarize_by_assignee()
    assert any("Henkel" in k for k in by_assignee)


def test_fto_disclaimer_is_non_empty_and_explicit():
    """Дисклеймер не должен быть пустым или тихо потеряться при рефакторинге."""
    assert len(FTO_DISCLAIMER) > 50
    assert "FTO" in FTO_DISCLAIMER or "заключение" in FTO_DISCLAIMER
