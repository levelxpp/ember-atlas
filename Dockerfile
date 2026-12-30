FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn pandas duckdb anthropic
COPY src ./src
COPY docs ./docs
COPY outputs/atlas.csv ./outputs/atlas.csv
EXPOSE 8000
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
