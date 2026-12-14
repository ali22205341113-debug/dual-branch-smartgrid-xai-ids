FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api_server.py .
COPY outputs/ ./outputs/

ENV IDS_API_HOST=0.0.0.0
ENV IDS_API_PORT=8000
ENV IDS_API_KEY=change-me-in-production

EXPOSE 8000

CMD ["python", "api_server.py"]
