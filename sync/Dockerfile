FROM python:3.11-slim

WORKDIR /app

# Install system deps for psycopg2 + docker CLI
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY sync_service.py .

CMD ["python", "sync_service.py"]