#!/bin/sh
set -e
case "$1" in
  api)
    exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers "${WEB_CONCURRENCY:-2}"
    ;;
  dashboard)
    exec streamlit run app.py
    ;;
  *)
    exec "$@"
    ;;
esac
