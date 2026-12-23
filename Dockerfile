
# 1. Start with an official Python base image
FROM python:3.12-slim

# 2. Set the working directory inside the container
WORKDIR /app

# 3. Copy runtime dependency definitions
COPY requirements-docker.txt .

# 4. Install Python dependencies
RUN pip install --no-cache-dir -r requirements-docker.txt

# 5. Copy application source code
COPY api/ ./api/
COPY src/ ./src/
COPY models/ ./models/

# 6. Expose the API port
EXPOSE 8000

# 7. Start the FastAPI application using Uvicorn
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
