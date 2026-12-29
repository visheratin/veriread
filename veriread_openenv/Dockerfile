FROM python:3.11-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    VERIREAD_DATASET=visheratin/veriread \
    VERIREAD_SPLIT=train \
    VERIREAD_MAX_TURNS=5 \
    VERIREAD_ENABLE_TOOLS=1 \
    PORT=8000

COPY pyproject.toml README.md ./
COPY veriread ./veriread
COPY veriread_openenv ./veriread_openenv

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir ".[openenv]"

EXPOSE 8000

CMD ["uvicorn", "veriread_openenv.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
