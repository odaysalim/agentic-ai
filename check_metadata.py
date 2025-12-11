#!/usr/bin/env python3
"""
Quick diagnostic to check what metadata is stored in the vector database.
Specifically looking at page numbers and source files.
"""

import os
from sqlalchemy import create_engine, text
from dotenv import load_dotenv
import json

load_dotenv()

# Database connection
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres_password@localhost:5432/rag_db")

print(f"Connecting to: {DATABASE_URL.split('@')[1] if '@' in DATABASE_URL else DATABASE_URL}")

engine = create_engine(DATABASE_URL)

with engine.connect() as conn:
    # 1. List all tables
    print("\n" + "="*60)
    print("TABLES IN DATABASE")
    print("="*60)
    result = conn.execute(text("""
        SELECT tablename FROM pg_tables
        WHERE schemaname = 'public'
        ORDER BY tablename
    """))
    tables = [row[0] for row in result.fetchall()]
    for t in tables:
        print(f"  - {t}")

    # 2. Check the embeddings table structure
    # Find the correct table - logs show "rag_embeddings_ollama" but tables have "data_" prefix
    table_name = None
    for t in tables:
        if 'rag_embeddings_ollama' in t:
            table_name = t
            break

    if not table_name:
        # Fallback to env var or first rag table
        table_name = os.getenv("VECTOR_TABLE_NAME", tables[0] if tables else "rag_embeddings_ollama")
    print(f"\n" + "="*60)
    print(f"CHECKING TABLE: {table_name}")
    print("="*60)

    # Get column names
    result = conn.execute(text(f"""
        SELECT column_name, data_type
        FROM information_schema.columns
        WHERE table_name = '{table_name}'
    """))
    columns = result.fetchall()
    print("\nColumns:")
    for col in columns:
        print(f"  - {col[0]}: {col[1]}")

    # 3. Sample some metadata to see what's stored
    print(f"\n" + "="*60)
    print("SAMPLE METADATA (first 5 rows)")
    print("="*60)

    result = conn.execute(text(f"""
        SELECT metadata_
        FROM {table_name}
        LIMIT 5
    """))

    for i, row in enumerate(result.fetchall(), 1):
        metadata = row[0]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)
        print(f"\n--- Row {i} ---")
        print(f"Keys: {list(metadata.keys())}")
        print(f"file_name: {metadata.get('file_name', 'NOT SET')}")
        print(f"source_file: {metadata.get('source_file', 'NOT SET')}")
        print(f"file_path: {metadata.get('file_path', 'NOT SET')}")
        print(f"page_number: {metadata.get('page_number', 'NOT SET')}")
        print(f"page_label: {metadata.get('page_label', 'NOT SET')}")

    # 4. Check unique page numbers
    print(f"\n" + "="*60)
    print("UNIQUE PAGE NUMBERS IN DATABASE")
    print("="*60)

    result = conn.execute(text(f"""
        SELECT DISTINCT
            metadata_->>'page_number' as page_number,
            metadata_->>'page_label' as page_label,
            COUNT(*) as count
        FROM {table_name}
        GROUP BY metadata_->>'page_number', metadata_->>'page_label'
        ORDER BY count DESC
        LIMIT 20
    """))

    print(f"\n{'page_number':<15} {'page_label':<15} {'count':<10}")
    print("-" * 40)
    for row in result.fetchall():
        print(f"{str(row[0]):<15} {str(row[1]):<15} {row[2]:<10}")

    # 5. Check unique source files
    print(f"\n" + "="*60)
    print("UNIQUE SOURCE FILES IN DATABASE")
    print("="*60)

    result = conn.execute(text(f"""
        SELECT DISTINCT
            metadata_->>'file_name' as file_name,
            COUNT(*) as chunk_count
        FROM {table_name}
        GROUP BY metadata_->>'file_name'
        ORDER BY chunk_count DESC
    """))

    for row in result.fetchall():
        print(f"  - {row[0]}: {row[1]} chunks")

print("\n" + "="*60)
print("DIAGNOSIS COMPLETE")
print("="*60)
