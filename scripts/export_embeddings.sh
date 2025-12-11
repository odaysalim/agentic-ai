#!/bin/bash
# Export embeddings and chunks from PostgreSQL
# Usage: ./scripts/export_embeddings.sh

set -e

EXPORT_DIR="data/exports"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
TABLE_NAME="data_rag_embeddings_ollama"
EXPORT_FILE="${EXPORT_DIR}/embeddings_ollama_${TIMESTAMP}.sql"

echo "=== Exporting Embeddings to ${EXPORT_FILE} ==="

# Create export directory if it doesn't exist
mkdir -p "${EXPORT_DIR}"

# Export the embeddings table using pg_dump
docker-compose exec -T postgres pg_dump \
  -U postgres \
  -d rag_db \
  --table=public.${TABLE_NAME} \
  --data-only \
  --column-inserts \
  > "${EXPORT_FILE}"

# Also export the table schema
SCHEMA_FILE="${EXPORT_DIR}/embeddings_schema.sql"
docker-compose exec -T postgres pg_dump \
  -U postgres \
  -d rag_db \
  --table=public.${TABLE_NAME} \
  --schema-only \
  > "${SCHEMA_FILE}"

# Get stats
ROW_COUNT=$(docker-compose exec -T postgres psql -U postgres -d rag_db -t -c "SELECT COUNT(*) FROM ${TABLE_NAME};")
FILE_SIZE=$(ls -lh "${EXPORT_FILE}" | awk '{print $5}')

echo ""
echo "=== Export Complete ==="
echo "Data file: ${EXPORT_FILE} (${FILE_SIZE})"
echo "Schema file: ${SCHEMA_FILE}"
echo "Total rows exported: ${ROW_COUNT}"
echo ""
echo "To import on another machine:"
echo "  1. Copy the data/exports/ folder to the new machine"
echo "  2. Run: ./scripts/import_embeddings.sh"
