name: Smart Retail Assistant CI/CD

on:
  push:
    branches: [ main,master ]
  pull_request:
    branches: [ main,master ]

env:
  # Docker Hub image name
  IMAGE_NAME: sowmya36/smart-retail-assistant

jobs:
  # ─────────────────────────────────────────────
  # JOB 1: Run tests
  # ─────────────────────────────────────────────
  test:
    name: Test (Python 3.10)
    runs-on: ubuntu-latest

    env:
      # Fake values so app imports don't crash during tests
      # Real secrets are only needed at deploy time
      AZURE_OPENAI_API_KEY: test-key
      AZURE_OPENAI_ENDPOINT: https://test.openai.azure.com/
      AZURE_OPENAI_DEPLOYMENT: gpt-4o
      AZURE_BLOB_CONNECTION_STRING: DefaultEndpointsProtocol=https;AccountName=test;AccountKey=dGVzdA==;EndpointSuffix=core.windows.net
      AZURE_SQL_CONNECTION_STRING: ""
      AZURE_SEARCH_ENDPOINT: https://test.search.windows.net
      AZURE_SEARCH_KEY: test-search-key

    steps:
      - name: Checkout code
        uses: actions/checkout@v4

      - name: Set up Python 3.10
        uses: actions/setup-python@v5
        with:
          python-version: '3.10'

      # Cache pip downloads so repeated runs are faster
      - name: Cache pip
        uses: actions/cache@v4
        with:
          path: ~/.cache/pip
          key: ${{ runner.os }}-pip-${{ hashFiles('requirements.txt') }}
          restore-keys: |
            ${{ runner.os }}-pip-

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install fastapi==0.111.0 "uvicorn[standard]==0.29.0" python-multipart pydantic==2.7.1 python-dotenv==1.0.1 httpx==0.27.0
          pip install xgboost==2.0.3 scikit-learn==1.4.2 pandas==2.2.2 numpy==1.26.4 joblib==1.4.2
          pip install langchain==0.2.0 langchain-openai==0.1.7 langchain-community==0.2.0 openai==1.30.1
          pip install faiss-cpu==1.7.4 sentence-transformers==2.7.0
          pip install azure-storage-blob==12.19.1 azure-search-documents==11.4.0 azure-core==1.30.1 azure-identity==1.16.0
          pip install sqlalchemy==2.0.30 starlette==0.46.0
          pip install pytest==8.2.0 pytest-asyncio==0.23.6
          pip install plotly

      - name: Train ML models (Phase 1)
        run: python backend/ml/run_phase1.py

      - name: Build FAISS vector index
        run: python backend/agents/build_index.py

      - name: Run tests
        run: pytest backend/tests/ -v --ignore=backend/tests/test_mcp.py

      - name: Run MCP tests
        run: pytest backend/tests/test_mcp.py -v

  # ─────────────────────────────────────────────
  # JOB 2: Build Docker image & push to Docker Hub
  # Only runs on push to main (not on PRs)
  # ─────────────────────────────────────────────
  build-and-push:
    name: Build & Push Docker Image
    needs: test
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main' && github.event_name == 'push'

    steps:
      - name: Checkout code
        uses: actions/checkout@v4

      # Builds multi-platform images faster
      - name: Set up Docker Buildx
        uses: docker/setup-buildx-action@v3

      - name: Login to Docker Hub
        uses: docker/login-action@v3
        with:
          username: ${{ secrets.DOCKER_USERNAME }}
          password: ${{ secrets.DOCKER_PASSWORD }}

      - name: Build and push Docker image
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          # Tag with both :latest and the commit SHA for traceability
          tags: |
            ${{ env.IMAGE_NAME }}:latest
            ${{ env.IMAGE_NAME }}:${{ github.sha }}
          # Cache layers between runs
          cache-from: type=gha
          cache-to: type=gha,mode=max

  # ─────────────────────────────────────────────
  # JOB 3: Deploy to Azure Container App
  # Runs after Docker image is pushed
  # ─────────────────────────────────────────────
  deploy:
    name: Deploy to Azure Container Apps
    needs: build-and-push
    runs-on: ubuntu-latest
    if: github.ref == 'refs/heads/main' && github.event_name == 'push'

    steps:
      - name: Checkout code
        uses: actions/checkout@v4

      - name: Login to Azure
        uses: azure/login@v2
        with:
          creds: ${{ secrets.AZURE_CREDENTIALS }}

      - name: Deploy to Azure Container App
        uses: azure/container-apps-deploy-action@v1
        with:
          # These match your existing Azure Container App
          resourceGroup: smart-retail-rg
          containerAppName: smartretailapi
          imageToDeploy: ${{ env.IMAGE_NAME }}:${{ github.sha }}
          # Inject all secrets as environment variables into the container
          environmentVariables: |
            AZURE_OPENAI_API_KEY=${{ secrets.AZURE_OPENAI_API_KEY }}
            AZURE_OPENAI_ENDPOINT=${{ secrets.AZURE_OPENAI_ENDPOINT }}
            AZURE_OPENAI_DEPLOYMENT=${{ secrets.AZURE_OPENAI_DEPLOYMENT }}
            AZURE_BLOB_CONNECTION_STRING=${{ secrets.AZURE_BLOB_CONNECTION_STRING }}
            AZURE_SQL_CONNECTION_STRING=${{ secrets.AZURE_SQL_CONNECTION_STRING }}
            AZURE_SEARCH_ENDPOINT=${{ secrets.AZURE_SEARCH_ENDPOINT }}
            AZURE_SEARCH_KEY=${{ secrets.AZURE_SEARCH_KEY }}