.PHONY: installer donnees exploration modeles tests

installer:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

donnees:
	PYTHONPATH=src .venv/bin/python -m prevision_conso.telechargement

exploration:
	PYTHONPATH=src .venv/bin/python -m prevision_conso.exploration

modeles:
	PYTHONPATH=src .venv/bin/python -m prevision_conso.modeles

tests:
	.venv/bin/python -m pytest -q
