"""
src/data_collection/patent_analyzer.py

Тематическая карта публичного патентного ландшафта (Henkel/3M/Sika) в
области toughening-механизмов структурных эпоксидных клеев.

==============================================================================
ЭТО НЕ ЮРИДИЧЕСКОЕ FTO-ЗАКЛЮЧЕНИЕ.
==============================================================================
Функции этого модуля дают ТЕМАТИЧЕСКУЮ ОСВЕДОМЛЁННОСТЬ (какие подходы к
toughening запатентованы, кем, в каком примерном диапазоне параметров) -
не оценку "нарушает/не нарушает" конкретная рецептура конкретный патент.
Такая оценка требует:
  - полнотекстового анализа ФОРМУЛЫ ИЗОБРЕТЕНИЯ (claims), а не реферата
  - проверки актуального правового статуса (действует/истёк/оспорен)
  - юрисдикции (US/EP/RU и т.д. - патент действует только там, где выдан
    или через региональные аналоги)
  - анализа патентным поверенным

Данные - data/01_raw/patent_landscape.json, найдены через публичный
патентный поиск (Google Patents, Justia, USPTO) 19.07.2026. Описания
патентов ниже - ПЕРЕФРАЗИРОВАНЫ, не дословные цитаты формулы изобретения.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


FTO_DISCLAIMER = (
    "Это тематическая карта публичного патентного ландшафта, НЕ юридическое "
    "заключение о свободе использования (FTO). Не принимайте решение о "
    "коммерческом запуске рецептуры на основе этого модуля без консультации "
    "патентного поверенного и полнотекстового анализа формулы изобретения "
    "релевантных патентов."
)


def load_patent_landscape(path: str | None = None) -> dict:
    if path is None:
        path = str(
            Path(__file__).resolve().parents[2] / "data" / "01_raw" / "patent_landscape.json"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def summarize_by_theme(landscape: dict | None = None) -> dict[str, list[dict]]:
    """Группирует патенты по theme - основа для тематической (не
    claim-by-claim) карты ландшафта."""
    if landscape is None:
        landscape = load_patent_landscape()

    by_theme: dict[str, list[dict]] = defaultdict(list)
    for patent in landscape["patents"]:
        by_theme[patent["theme"]].append(
            {
                "assignee": patent["assignee"],
                "patent_number": patent["patent_number"],
                "title": patent["title"],
                "url": patent["url"],
            }
        )
    return dict(by_theme)


def summarize_by_assignee(landscape: dict | None = None) -> dict[str, list[dict]]:
    """Группирует патенты по правообладателю - какая компания в какой
    toughening-механизм публично инвестирует патентами."""
    if landscape is None:
        landscape = load_patent_landscape()

    by_assignee: dict[str, list[dict]] = defaultdict(list)
    for patent in landscape["patents"]:
        by_assignee[patent["assignee"]].append(
            {
                "patent_number": patent["patent_number"],
                "title": patent["title"],
                "theme": patent["theme"],
                "url": patent["url"],
            }
        )
    return dict(by_assignee)


def print_landscape_report(landscape: dict | None = None) -> None:
    """Печатает тематический отчёт с обязательным дисклеймером в начале
    и в конце - модуль не должен использоваться без него."""
    if landscape is None:
        landscape = load_patent_landscape()

    print("=" * 78)
    print("⚠️  ", FTO_DISCLAIMER)
    print("=" * 78)
    print()

    by_theme = summarize_by_theme(landscape)
    for theme, patents in by_theme.items():
        note = landscape.get("thematic_summary", {}).get(theme, {}).get("note", "")
        print(f"### {theme} ({len(patents)} патентов)")
        if note:
            print(f"    {note}")
        for p in patents:
            print(f"    - [{p['assignee']}] {p['patent_number']}: {p['title']}")
            print(f"      {p['url']}")
        print()

    print("=" * 78)
    print("⚠️  ", FTO_DISCLAIMER)
    print("=" * 78)


if __name__ == "__main__":
    print_landscape_report()
