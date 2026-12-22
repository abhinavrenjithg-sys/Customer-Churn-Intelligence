# Production image: serves the REST API by default (port 8000).
# Run the dashboard instead with:  docker run -p 8501:8501 churn-intelligence dashboard
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# libgomp is needed by scikit-learn / xgboost for parallel inference
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src/ src/
COPY api/ api/
COPY dashboard/ dashboard/
COPY static/ static/
COPY app.py main.py ./
COPY .streamlit/ .streamlit/
COPY artifacts/ artifacts/
COPY reports/ reports/
COPY data/ data/
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 app && chmod +x /usr/local/bin/docker-entrypoint.sh && chown -R app /app
USER app

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fs http://localhost:8000/health || curl -fs http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["api"]
