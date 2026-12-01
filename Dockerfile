# 1. Official lightweight Python image
FROM python:3.11-slim

# 2. Container ke andar working directory set karein
WORKDIR /app

# 3. System level dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 4. Dependencies copy karein aur install karein
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 5. Project ka baaki saara code container me copy karein
COPY . .

# Ensure runtime directories exist for volume mounts
RUN mkdir -p /app/data /app/saved_models

# 6. Streamlit ka default port expose karein
EXPOSE 8501

# 7. Healthcheck define karein
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

# 8. App run karne ka command
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]