FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
# UniMamba runs on the CPU here: the small CPU-only PyTorch build (no CUDA libraries)
RUN pip install --no-cache-dir torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cpu
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Model code only (not the training scripts or datasets); the trained weights come with backend/models/
COPY ml/hydrolens_ml/ hydrolens_ml/
COPY backend/ .
EXPOSE 8000
# Apply migrations, then serve
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers --forwarded-allow-ips=*"]
