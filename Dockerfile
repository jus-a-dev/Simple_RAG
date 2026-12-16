# Django 6 needs Python >= 3.12.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    sqlite3 \
    libsqlite3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
ENV NLTK_DATA="/app/nltk_data"
RUN mkdir -m 700 /app/nltk_data \
    && python -m nltk.downloader -q -d /app/nltk_data punkt_tab \
    && test -f /app/nltk_data/tokenizers/punkt_tab/english/collocations.tab

COPY . .

# Persistent volume: SQLite, uploads, SQuAD files, model cache (and Qdrant data in embedded mode).
RUN mkdir -p /app/data

EXPOSE 8000

ENV PYTHONUNBUFFERED=1
ENV DJANGO_SETTINGS_MODULE="pdf_chat_project.settings"
ENV DATA_DIR="/app/data"

# Each worker holds its own copy of the ONNX models (~0.6 GB), so scale with threads, not workers.
# With embedded Qdrant (no QDRANT_URL) run exactly one worker: only one process may open the store.
CMD ["sh", "-c", "python manage.py migrate && python manage.py collectstatic --noinput && gunicorn pdf_chat_project.wsgi:application --bind 0.0.0.0:8000 --workers ${WEB_WORKERS:-2} --threads ${WEB_THREADS:-4} --timeout 180 --forwarded-allow-ips='*' --access-logfile - --error-logfile -"]
