PYTHON ?= .venv/Scripts/python.exe
PIP := $(PYTHON) -m pip

.PHONY: help install test test-cov preparar-datos train train-quick app clean

help:
	@echo "Targets disponibles:"
	@echo "  install         Instala dependencias y pytest"
	@echo "  test            Ejecuta las 120 pruebas unitarias"
	@echo "  test-cov        Ejecuta pruebas con cobertura"
	@echo "  preparar-datos  Extrae el ZIP del dataset"
	@echo "  train           Entrena 10 épocas con el dataset real"
	@echo "  train-quick     Entrena 1 época para comprobación rápida"
	@echo "  app             Inicia la interfaz Gradio"
	@echo "  clean           Borra cachés de Python y pytest"

install:
	$(PIP) install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

test-cov:
	$(PYTHON) -m pytest -q --cov=datos_modelo --cov=modulo_entrenar --cov=modulo3_gradcam --cov=modulo4_interfaz_web --cov-report=term-missing

preparar-datos:
	$(PYTHON) -c "from datos_modelo import preparar_dataset; preparar_dataset()"

train: preparar-datos
	$(PYTHON) modulo_entrenar.py

train-quick: preparar-datos
	$(PYTHON) -c "import modulo_entrenar; modulo_entrenar.entrenar(epochs=1)"

app:
	$(PYTHON) modulo4_interfaz_web.py

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in [pathlib.Path('__pycache__'), pathlib.Path('.pytest_cache'), pathlib.Path('tests/__pycache__'), pathlib.Path('.coverage')]]"
