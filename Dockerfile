FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

# Install CPU-only PyTorch first to avoid large CUDA downloads, then app & embedding dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
       "langchain-core>=0.3.85,<1.0.0" \
       "langchain-openai>=0.3.30,<1.0.0" \
       "langchain-anthropic>=0.3.20,<1.0.0" \
       "langchain-huggingface>=0.3.0,<1.0.0" \
       sentence-transformers

# Pre-download the multilingual embedding model so local_files_only=True works offline
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('intfloat/multilingual-e5-base')"

COPY . .

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
