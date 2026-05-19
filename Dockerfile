FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential curl \
 && rm -rf /var/lib/apt/lists/*

# Copy source BEFORE installing — `pyproject.toml` declares
# `[tool.setuptools] packages = ["app", "model_server"]`, so setuptools
# checks for those directories at install time. We trade some layer-cache
# granularity for a build that actually works.
COPY pyproject.toml ./
COPY app ./app
COPY model_server ./model_server
COPY prompts ./prompts
COPY alembic.ini ./alembic.ini
COPY alembic ./alembic

RUN pip install --upgrade pip && pip install .

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
