FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml requirements.txt ./
COPY src ./src
COPY static ./static

RUN pip install --no-cache-dir .

ENV PORT=8080

CMD ["sh", "-c", "uvicorn qa_agent.main:app --host 0.0.0.0 --port ${PORT}"]
