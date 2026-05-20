FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first (much smaller than default GPU build)
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install the rest of the dependencies
COPY api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only what the API needs at runtime
COPY api/ api/
COPY models/ models/
COPY training/calorie_map.json training/calorie_map.json

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
