#!/bin/bash
# Import embeddings and chunks into PostgreSQL
# Usage: ./scripts/import_embeddings.sh [export_file]

set -e

EXPORT_DIR="data/exports"

# Find the most recent export file if not specified
if [ -z "$1" ]; then
  EXPORT_FILE=$(ls -t ${EXPORT_DIR}/embeddings_ollama_*.sql 2>/dev/null | head -1)
  if [ -z "$EXPORT_FILE" ]; then
    echo "Error: No export file found in ${EXPORT_DIR}/"
    echo "Usage: ./scripts/import_embeddings.sh [export_file]"
    exit 1
  fi
else
  EXPORT_FILE="$1"
fi

SCHEMA_FILE="${EXPORT_DIR}/embeddings_schema.sql"

echo "=== Importing Embeddings from ${EXPORT_FILE} ==="

# Check if files exist
if [ ! -f "$EXPORT_FILE" ]; then
  echo "Error: Export file not found: ${EXPORT_FILE}"
  exit 1
fi

# Wait for postgres to be ready
echo "Waiting for PostgreSQL to be ready..."
until docker-compose exec -T postgres pg_isready -U postgres > /dev/null 2>&1; do
  sleep 1
done

# Enable pgvector extension if not already enabled
echo "Enabling pgvector extension..."
docker-compose exec -T postgres psql -U postgres -d rag_db -c "CREATE EXTENSION IF NOT EXISTS vector;"

# Create table if schema file exists
if [ -f "$SCHEMA_FILE" ]; then
  echo "Creating table schema..."
  docker-compose exec -T postgres psql -U postgres -d rag_db < "${SCHEMA_FILE}" 2>/dev/null || true
fi

# Clear existing data (optional - comment out to append instead)
TABLE_NAME="data_rag_embeddings_ollama"
echo "Clearing existing data from ${TABLE_NAME}..."
docker-compose exec -T postgres psql -U postgres -d rag_db -c "TRUNCATE TABLE ${TABLE_NAME};" 2>/dev/null || true

# Import the data
echo "Importing data..."
docker-compose exec -T postgres psql -U postgres -d rag_db < "${EXPORT_FILE}"

# Verify import
ROW_COUNT=$(docker-compose exec -T postgres psql -U postgres -d rag_db -t -c "SELECT COUNT(*) FROM ${TABLE_NAME};")

echo ""
echo "=== Import Complete ==="
echo "Total rows imported: ${ROW_COUNT}"
echo ""
echo "You can now start the RAG API:"
echo "  docker-compose up -d rag-api"
