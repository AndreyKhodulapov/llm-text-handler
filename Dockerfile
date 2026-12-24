FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        -c requirements.txt torch \
    && pip install --no-cache-dir -r requirements.txt

RUN useradd --create-home --uid 10001 handler \
    && mkdir -p /data/models /data/documents /app/logs \
    && chown handler:handler /data/models /data/documents /app/logs
COPY app/ app/
USER handler

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
