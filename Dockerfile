FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
EXPOSE 8000 8501
CMD ["sh", "-c", "python -m scripts.setup --if-missing && uvicorn app.api:app --host 0.0.0.0 --port 8000"]
