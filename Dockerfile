FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies for PDF processing and ML
RUN apt-get update && apt-get install -y \
    build-essential \
    libffi-dev \
    libssl-dev \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Copy source code
COPY src/ /app/
COPY configs/ /app/configs/
COPY data/ /app/data/

# Install Python dependencies
# A2A SDK and server dependencies
RUN pip install --no-cache-dir \
    "a2a-sdk[http-server]>=0.3.0" \
    click>=8.1.8 \
    httpx>=0.28.1 \
    pydantic>=2.11.4 \
    python-dotenv>=1.1.0 \
    uvicorn>=0.34.2

# Core ML/LLM framework
RUN pip install --no-cache-dir \
    langgraph>=0.2.28 \
    langchain>=0.3.0 \
    langchain-core>=0.3.0 \
    langchain-groq>=0.2.0 \
    langchain-community>=0.3.0 \
    groq>=0.11.0

# Vector database and embeddings
RUN pip install --no-cache-dir \
    chromadb>=0.5.15 \
    sentence-transformers>=3.0.0

# Document parsing
RUN pip install --no-cache-dir \
    PyMuPDF>=1.24.0 \
    pdfplumber>=0.11.0 \
    tabulate>=0.9.0

# Web search
RUN pip install --no-cache-dir \
    tavily-python>=0.5.0

# Utilities
RUN pip install --no-cache-dir \
    pyyaml>=6.0.1 \
    pydantic-settings>=2.6.0 \
    tenacity>=9.0.0 \
    numpy>=1.26.0 \
    pandas>=2.2.0 \
    nltk>=3.8.0 \
    loguru>=0.7.0 \
    rich>=13.0.0 \
    requests>=2.32.0 \
    cachetools>=5.5.0 \
    typing-extensions>=4.12.0

# Download NLTK data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

# Expose port
EXPOSE 5000

# Run the agent
CMD ["python", "__main__.py", "--host", "0.0.0.0", "--port", "5000"]
