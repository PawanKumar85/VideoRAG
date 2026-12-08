FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install .

COPY vidsearch ./vidsearch
COPY web ./web

EXPOSE 8000

CMD ["uvicorn", "vidsearch.api:app", "--host", "0.0.0.0", "--port", "8000"]
