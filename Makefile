all: data atlas test
data:
	python src/download.py
atlas:
	python src/build.py && python src/model.py && python src/validate.py && python src/jharia.py && python src/worldcheck.py && python src/export.py && python src/figure.py
test:
	python -m pytest -q
serve:
	uvicorn api:app --app-dir src --reload
