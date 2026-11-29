FROM python:3.13-slim

WORKDIR /app

# Mount /data to persistent storage when deploying the container.
ENV CHAT_DB_PATH=/data/chat_sessions.sqlite3
RUN mkdir -p /data
VOLUME ["/data"]

# Install system dependencies if needed
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code
COPY . .

# Expose the port FastAPI runs on
EXPOSE 8000

# Run the application using uvicorn
CMD python -m uvicorn main:app --host 0.0.0.0 --port ${PORT:-8000}
