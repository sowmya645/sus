# Smart Retail Assistant — Dockerfile
FROM python:3.10-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=9000 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=5

RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip

# Chunk 1: Core web + ML
RUN pip install --no-cache-dir \
    fastapi==0.111.0 \
    "uvicorn[standard]==0.29.0" \
    python-multipart==0.0.9 \
    pydantic==2.7.1 \
    xgboost==2.0.3 \
    scikit-learn==1.4.2 \
    pandas==2.2.2 \
    numpy==1.26.4 \
    joblib==1.4.2 \
    python-dotenv==1.0.1 \
    httpx==0.27.0 \
    sqlalchemy==2.0.30

# Chunk 2: Azure SDK
RUN pip install --no-cache-dir \
    azure-storage-blob==12.19.1 \
    azure-search-documents==11.4.0 \
    azure-core==1.30.1 \
    azure-keyvault-secrets==4.8.0 \
    azure-identity==1.16.0

# Chunk 3: LangChain + OpenAI
RUN pip install --no-cache-dir \
    langchain==0.2.0 \
    langchain-openai==0.1.7 \
    langchain-community==0.2.0 \
    openai==1.30.1

# Chunk 4: Install torch CPU-only FIRST (much smaller than default ~2GB -> ~200MB)
RUN pip install --no-cache-dir \
    torch==2.3.0 --index-url https://download.pytorch.org/whl/cpu

# Chunk 5: sentence-transformers + faiss (now uses CPU torch already installed)
RUN pip install --no-cache-dir \
    sentence-transformers==2.7.0 \
    faiss-cpu==1.7.4

# Chunk 6: Testing + extras
RUN pip install --no-cache-dir \
    pytest==8.2.0 \
    pytest-asyncio==0.23.6 \
    pyodbc==5.1.0

COPY backend/ ./backend/
COPY data/raw/ ./data/raw/
COPY scripts/ ./scripts/
COPY notebooks/ ./notebooks/
COPY adf/ ./adf/
COPY frontend/ ./frontend/

RUN python backend/ml/run_phase1.py
RUN python backend/agents/build_index.py

EXPOSE 9000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:9000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "9000"]
