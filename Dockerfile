FROM python:3.12-slim

WORKDIR /app

# System dependencies for ChromaDB, sentence-transformers, PyMuPDF
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir fastapi uvicorn[standard] python-multipart

# Copy application code
COPY rag_pipeline.py .
COPY document_processor.py .
COPY local_db.py .
COPY api.py .
COPY documents ./documents

# Create data and chroma_db directories
RUN mkdir -p /app/data /app/chroma_db

# Expose FastAPI port
EXPOSE 8000

# Run the API
CMD ["python", "api.py"]
