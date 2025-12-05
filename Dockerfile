# Dockerfile — improved for ONNX runtime (locale + smaller image hygiene)
FROM python:3.10-slim

# avoid prompts during apt
ENV DEBIAN_FRONTEND=noninteractive

# Ensure locale is available for onnxruntime string_normalizer (en_US.UTF-8)
RUN apt-get update && \
    apt-get install -y --no-install-recommends locales && \
    sed -i '/en_US.UTF-8/s/^# //g' /etc/locale.gen || true && \
    locale-gen en_US.UTF-8 && \
    update-locale LANG=en_US.UTF-8 && \
    rm -rf /var/lib/apt/lists/*

# set environment locale vars (exported into container)
ENV LANG=en_US.UTF-8
ENV LANGUAGE=en_US:en
ENV LC_ALL=en_US.UTF-8
ENV PORT=8000

WORKDIR /app

# Copy project
COPY . /app

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

# Run Uvicorn (production-like)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
