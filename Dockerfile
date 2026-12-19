# Aplikasi demo (ONNX, CPU) — cocok untuk VPS kecil (RAM 1–2 GB cukup)
#   docker build -t gempa-picker .
#   docker run -d --name gempa-picker -p 7860:7860 --restart unless-stopped gempa-picker
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv

COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt

COPY src src
COPY app app
# hasil notebook 08–09: phasepicker.onnx, phasepicker.json, demo_samples.npz, indonesia_*.csv, indonesia_waves.npz
COPY exports exports

EXPOSE 7860
CMD ["python", "app/app.py", "--host", "0.0.0.0", "--port", "7860"]
