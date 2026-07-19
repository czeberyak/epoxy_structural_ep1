# Makefile для автоматизации R&D-пайплайна EP-1 (Epoxy Structural Adhesives)

# Определение переменных
PYTHON = .venv/bin/python
PIP = .venv/bin/pip
STREAMLIT = .venv/bin/streamlit

.PHONY: all venv install lint format test run-doe run-pipeline clean help

all: install run-doe

# Создание виртуального окружения
venv:
	@echo "🚀 Создание виртуального окружения..."
	python3 -m venv .venv

# Установка зависимостей проекта
install: venv
	@echo "📦 Обновление pip и установка зависимостей..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# Проверка качества кода (Linter + Static Typing)
lint:
	@echo "🔍 Проверка качества кода с помощью flake8 и mypy..."
	$(PYTHON) -m flake8 src/ scripts/
	$(PYTHON) -m mypy src/

# Автоматическое форматирование кода по стандарту PEP 8
format:
	@echo "🎨 Форматирование кода с помощью black и isort..."
	$(PYTHON) -m black src/ scripts/
	$(PYTHON) -m isort src/ scripts/

# Запуск юнит-тестов (физико-химические валидаторы, стехиометрический калькулятор)
test:
	@echo "🧪 Запуск тестов..."
	$(PYTHON) -m pytest tests/

# Генерация матрицы экспериментов DOE (Box-Behnken)
run-doe:
	@echo "📊 Генерация физически корректной DOE матрицы..."
	$(PYTHON) src/analysis/doe_generator.py

# Полный прогон пайплайна (сбор данных -> расчеты -> суррогатное моделирование)
run-pipeline:
	@echo "⚙️ Запуск сквозного пайплайна..."
	$(PYTHON) scripts/run_pipeline.py

# Запуск интерактивного Streamlit приложения
streamlit:
	@echo "🖥️ Запуск Streamlit демо-приложения..."
	$(STREAMLIT) run streamlit_app.py

# Очистка кэша и временных файлов
clean:
	@echo "🧹 Очистка временных файлов и кэша..."
	rm -rf venv
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	find . -type d -name ".mypy_cache" -exec rm -r {} +
	find . -type d -name ".pytest_cache" -exec rm -r {} +

# Вывод доступных команд
help:
	@echo "Доступные команды:"
	@echo "  make venv         - Создать виртуальное окружение"
	@echo "  make install      - Установить зависимости"
	@echo "  make lint         - Проверить код линтерами (flake8, mypy)"
	@echo "  make format       - Отформатировать код (black, isort)"
	@echo "  make test         - Запустить тесты"
	@echo "  make run-doe      - Сгенерировать матрицу планирования эксперимента (DOE)"
	@echo "  make run-pipeline - Выполнить весь расчетный конвейер"
	@echo "  make streamlit    - Запустить веб-интерфейс"
	@echo "  make clean        - Полная очистка окружения и кэша"