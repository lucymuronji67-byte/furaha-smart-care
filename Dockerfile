# Pinned to a specific patch release: a clinic deployment should rebuild to the
# same image next month, not to whatever 3.12 became.
FROM python:3.12.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    TZ=Africa/Nairobi

WORKDIR /app

# Dependencies first, so a code change does not re-resolve the wheel set.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY otsupport/ ./otsupport/
COPY app/ ./app/
COPY docs/ ./docs/
COPY scripts/ ./scripts/

# The data directory holds the live database, the pseudonym salt and the session
# secret. Mount it as a volume - losing it loses the clinical record.
RUN mkdir -p /app/data /app/models /app/reports \
 && useradd --create-home --uid 10001 otsupport \
 && chown -R otsupport:otsupport /app
USER otsupport

VOLUME ["/app/data", "/app/models", "/app/reports"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

# One worker on purpose. SQLite in WAL mode handles concurrent readers well, and
# a single clinic's load does not justify the coordination a worker pool needs.
CMD ["python", "-m", "uvicorn", "app.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1", \
     "--proxy-headers", "--forwarded-allow-ips", "*"]
