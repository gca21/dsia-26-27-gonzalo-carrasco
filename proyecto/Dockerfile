FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY satellites/ satellites/
RUN python -m pip install --no-cache-dir .

EXPOSE 8000 8501

CMD ["python", "-m", "satellites.web", "--host", "0.0.0.0", "--output-dir", "output"]
