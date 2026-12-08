FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY backend/requirements.txt /app/requirements.txt

RUN pip install --no-cache-dir -r requirements.txt

COPY backend/ /app/backend/

COPY data/processed/weekly_usage.parquet /app/data/processed/weekly_usage.parquet

COPY data/processed/espn_ownership.csv /app/data/processed/espn_ownership.csv

ENV PORT=8080

EXPOSE 8080

CMD ["sh", "-c", "exec uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
