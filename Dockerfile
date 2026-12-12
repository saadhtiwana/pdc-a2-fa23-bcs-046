FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1

# slow layers first, so they stay cached between builds
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# train.py is copied so the app uses the same preprocessing as the training
COPY kaggle/train.py app/main.py ./

# only this layer changes on a retrain
COPY model.pt metrics.json ./

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
