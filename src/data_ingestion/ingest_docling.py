"""
Document Ingestion Pipeline using Docling with CORRECT page number extraction.

FULLY OPEN SOURCE APPROACH:
- Docling: PDF parsing with page-level granularity
- Ollama: Embeddings (mxbai-embed-large, 1024 dim)
- Ollama: Context generation (qwen2.5:3b or configured model)

This implements Anthropic's Contextual RAG approach.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Docling imports - use native API for page-level access
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import PdfFormatOption

# LlamaIndex imports
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TextNode
from llama_index.vector_stores.postgres import PGVectorStore

# Ollama for embeddings and context generation (fully open source)
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama as OllamaLLM

# Import settings
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.config.settings import (
    CONFIG, DATABASE_URL,
    CHUNK_SIZE, CHUNK_OVERLAP,
    RAW_DATA_DIR, CONTEXT_GENERATION_ENABLED, CONTEXT_PROMPT_TEMPLATE
)

# ============================================================
# CONFIGURATION - Fully Open Source: Ollama for Everything
# ============================================================
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large")
OLLAMA_CONTEXT_MODEL = os.getenv("OLLAMA_CONTEXT_MODEL", "qwen2.5:3b")
EMBED_DIM = 1024  # mxbai-embed-large dimension

# Table name - will overwrite existing
TABLE_NAME = os.getenv("VECTOR_TABLE_NAME", "rag_embeddings_ollama")


class DoclingIngester:
    """
    Document ingestion with Docling + Fully Open Source approach:
    - Ollama for embeddings (mxbai-embed-large, 1024 dim)
    - Ollama for context generation (qwen2.5:3b or configured model)
    - Docling for PDF parsing with page numbers
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        table_name: Optional[str] = None,
        generate_context: bool = True
    ):
        self.data_dir = data_dir or RAW_DATA_DIR
        self.table_name = table_name or TABLE_NAME
        self.generate_context = generate_context and CONTEXT_GENERATION_ENABLED

        # Initialize Docling converter with optimized settings
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = False  # Disable OCR for speed (enable if needed)
        pipeline_options.do_table_structure = True

        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

        # Initialize models and vector store
        self._setup_models()
        self._setup_vector_store()

        # Initialize node parser for chunking
        self.node_parser = SentenceSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP
        )

        logger.info(f"DoclingIngester initialized (FULLY OPEN SOURCE):")
        logger.info(f"  - Data directory: {self.data_dir}")
        logger.info(f"  - Table name: {self.table_name}")
        logger.info(f"  - Embeddings: Ollama ({OLLAMA_EMBEDDING_MODEL}, {EMBED_DIM} dim)")
        logger.info(f"  - Context LLM: Ollama ({OLLAMA_CONTEXT_MODEL})")
        logger.info(f"  - Context generation: {self.generate_context}")

    def _setup_models(self):
        """
        Configure fully open source models:
        - Ollama for embeddings (mxbai-embed-large, 1024 dim)
        - Ollama for context generation (qwen2.5:3b or configured model)
        """
        # EMBEDDINGS: Ollama (mxbai-embed-large, 1024 dim)
        self.embed_model = OllamaEmbedding(
            model_name=OLLAMA_EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
            request_timeout=120.0
        )
        logger.info(f"Embeddings: Ollama {OLLAMA_EMBEDDING_MODEL} @ {OLLAMA_BASE_URL}")

        # CONTEXT GENERATION: Ollama (qwen2.5:3b or configured model)
        self.context_llm = None
        if self.generate_context:
            self.context_llm = OllamaLLM(
                model=OLLAMA_CONTEXT_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0.1,
                request_timeout=120.0
            )
            logger.info(f"Context LLM: Ollama {OLLAMA_CONTEXT_MODEL} @ {OLLAMA_BASE_URL}")

        Settings.embed_model = self.embed_model

    def _setup_vector_store(self):
        """Initialize PostgreSQL vector store."""
        if not DATABASE_URL:
            raise ValueError("DATABASE_URL not set")

        db_url_parts = urlparse(DATABASE_URL)

        self.vector_store = PGVectorStore.from_params(
            host=db_url_parts.hostname,
            port=db_url_parts.port or 5432,
            database=db_url_parts.path.lstrip('/'),
            user=db_url_parts.username,
            password=db_url_parts.password,
            table_name=self.table_name,
            embed_dim=EMBED_DIM,
            hybrid_search=True,
            text_search_config="english"
        )
        logger.info(f"Vector store: {db_url_parts.hostname}:{db_url_parts.port}/{self.table_name} ({EMBED_DIM} dim)")

    def _categorize_document(self, file_path: Path) -> str:
        """Categorize document based on filename."""
        filename_lower = file_path.name.lower()

        if "hr" in filename_lower or "bylaw" in filename_lower:
            return "hr"
        elif "infosec" in filename_lower or "security" in filename_lower:
            return "infosec"
        elif "ariba" in filename_lower:
            return "procurement_ariba"
        elif "business" in filename_lower and "process" in filename_lower:
            return "procurement_business"
        elif "standard" in filename_lower or "abu dhabi" in filename_lower:
            return "procurement_standards"
        elif "procurement" in filename_lower:
            return "procurement_all"
        else:
            return "general"

    def _generate_chunk_context(self, chunk_text: str, document_text: str) -> str:
        """Generate contextual summary for a chunk using Ollama LLM."""
        if not self.generate_context or not self.context_llm:
            return ""

        max_doc_chars = 8000
        doc_excerpt = document_text[:max_doc_chars]
        if len(document_text) > max_doc_chars:
            doc_excerpt += "\n... [truncated]"

        prompt = CONTEXT_PROMPT_TEMPLATE.format(
            WHOLE_DOCUMENT=doc_excerpt,
            CHUNK_CONTENT=chunk_text
        )

        try:
            response = self.context_llm.complete(prompt)
            return str(response).strip()
        except Exception as e:
            logger.warning(f"Context generation failed: {e}")
            return ""

    def _extract_pages_from_docling(self, file_path: Path) -> List[dict]:
        """
        Extract text with page numbers using Docling's native API.

        Returns list of dicts: [{"page": 1, "text": "..."}, {"page": 2, "text": "..."}, ...]
        """
        logger.info(f"Extracting pages from: {file_path.name}")

        try:
            # Convert document with Docling
            result = self.converter.convert(str(file_path))
            doc = result.document

            # Extract text by page
            pages = []

            # Method 1: Try to get page-level content from Docling's document structure
            if hasattr(doc, 'pages') and doc.pages:
                for page_num, page in enumerate(doc.pages, start=1):
                    page_text = ""
                    if hasattr(page, 'text'):
                        page_text = page.text
                    elif hasattr(page, 'get_text'):
                        page_text = page.get_text()

                    if page_text.strip():
                        pages.append({
                            "page": page_num,
                            "text": page_text.strip()
                        })

                if pages:
                    logger.info(f"Extracted {len(pages)} pages using Docling pages API")
                    return pages

            # Method 2: Use document's content items with page references
            if hasattr(doc, 'iterate_items'):
                page_texts = {}
                for item, level in doc.iterate_items():
                    # Get page number from item's provenance
                    page_num = 1  # default
                    if hasattr(item, 'prov') and item.prov:
                        for prov in item.prov:
                            if hasattr(prov, 'page_no'):
                                page_num = prov.page_no
                                break

                    # Get text content
                    text = ""
                    if hasattr(item, 'text'):
                        text = item.text
                    elif hasattr(item, 'get_text'):
                        text = item.get_text()

                    if text.strip():
                        if page_num not in page_texts:
                            page_texts[page_num] = []
                        page_texts[page_num].append(text.strip())

                if page_texts:
                    for page_num in sorted(page_texts.keys()):
                        pages.append({
                            "page": page_num,
                            "text": "\n\n".join(page_texts[page_num])
                        })
                    logger.info(f"Extracted {len(pages)} pages using iterate_items API")
                    return pages

            # Method 3: Fallback to markdown export and try to detect page breaks
            markdown = doc.export_to_markdown()
            if markdown:
                # If no page structure found, treat as single page with warning
                logger.warning(f"Could not extract page structure for {file_path.name}, using single page")
                pages.append({
                    "page": 1,
                    "text": markdown
                })
                return pages

            logger.error(f"No content extracted from {file_path.name}")
            return []

        except Exception as e:
            logger.error(f"Error extracting pages from {file_path}: {e}")
            import traceback
            traceback.print_exc()
            return []

    def process_document(self, file_path: Path) -> List[TextNode]:
        """
        Process a document with correct page number extraction.
        """
        logger.info(f"Processing: {file_path.name}")

        # Extract pages using Docling
        pages = self._extract_pages_from_docling(file_path)

        if not pages:
            logger.warning(f"No pages extracted from {file_path.name}")
            return []

        # Get full document text for context generation
        full_text = "\n\n".join([p["text"] for p in pages])
        category = self._categorize_document(file_path)

        all_nodes = []

        for page_data in pages:
            page_num = page_data["page"]
            page_text = page_data["text"]

            if not page_text.strip():
                continue

            # Split page text into chunks
            # Create a temporary TextNode to use the parser
            from llama_index.core.schema import Document as LIDocument
            temp_doc = LIDocument(text=page_text)
            chunks = self.node_parser.get_nodes_from_documents([temp_doc])

            for chunk_idx, chunk in enumerate(chunks):
                chunk_text = chunk.get_content()

                # Generate context if enabled
                context = ""
                if self.generate_context:
                    context = self._generate_chunk_context(chunk_text, full_text)

                # Create node with CORRECT page number
                node = TextNode(
                    text=chunk_text,
                    metadata={
                        "file_name": file_path.name,
                        "file_path": str(file_path),
                        "category": category,
                        "page_number": page_num,  # CORRECT page number!
                        "chunk_index": chunk_idx,
                        "context": context,
                        "source_file": file_path.name,
                    },
                    excluded_embed_metadata_keys=["file_path", "chunk_index"],
                    excluded_llm_metadata_keys=["file_path", "chunk_index"],
                )
                all_nodes.append(node)

        logger.info(f"Created {len(all_nodes)} nodes from {file_path.name} ({len(pages)} pages)")
        return all_nodes

    def ingest_single_file(self, file_path: Path) -> int:
        """Ingest a single PDF file."""
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            return 0

        logger.info(f"Ingesting single file: {file_path.name}")

        nodes = self.process_document(file_path)

        if not nodes:
            logger.warning(f"No nodes created from {file_path.name}")
            return 0

        logger.info(f"Creating vector index with {len(nodes)} nodes...")

        # Generate embeddings for each node
        for node in nodes:
            node.embedding = self.embed_model.get_text_embedding(node.get_content())

        # Explicitly add nodes to the vector store
        self.vector_store.add(nodes)

        logger.info(f"Successfully ingested {len(nodes)} nodes into {self.table_name}")
        return len(nodes)

    def ingest_directory(self, file_patterns: List[str] = None) -> int:
        """Ingest all PDF documents from the data directory."""
        if file_patterns is None:
            file_patterns = ["*.pdf", "*.PDF"]

        pdf_files = []
        for pattern in file_patterns:
            pdf_files.extend(self.data_dir.glob(pattern))

        if not pdf_files:
            logger.warning(f"No PDF files found in {self.data_dir}")
            return 0

        logger.info(f"Found {len(pdf_files)} PDF files")

        all_nodes = []
        for pdf_file in pdf_files:
            nodes = self.process_document(pdf_file)
            all_nodes.extend(nodes)

        if not all_nodes:
            logger.warning("No nodes created")
            return 0

        logger.info(f"Creating vector index with {len(all_nodes)} nodes...")

        # Generate embeddings for each node
        for i, node in enumerate(all_nodes):
            node.embedding = self.embed_model.get_text_embedding(node.get_content())
            if (i + 1) % 10 == 0:
                logger.info(f"Generated embeddings for {i + 1}/{len(all_nodes)} nodes")

        # Explicitly add nodes to the vector store
        self.vector_store.add(all_nodes)

        logger.info(f"Successfully ingested {len(all_nodes)} nodes into {self.table_name}")
        return len(all_nodes)


def ingest_documents(
    data_dir: Optional[str] = None,
    table_name: Optional[str] = None,
    generate_context: bool = True,
    single_file: Optional[str] = None
) -> int:
    """Convenience function to ingest documents."""
    data_path = Path(data_dir) if data_dir else None
    ingester = DoclingIngester(
        data_dir=data_path,
        table_name=table_name,
        generate_context=generate_context
    )

    if single_file:
        # Ingest single file
        file_path = Path(single_file)
        if not file_path.is_absolute():
            # If relative path, look in data_dir
            file_path = (data_path or RAW_DATA_DIR) / single_file
        return ingester.ingest_single_file(file_path)
    else:
        return ingester.ingest_directory()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest documents with Docling (with page numbers)")
    parser.add_argument("--data-dir", type=str, default=None, help="PDF directory")
    parser.add_argument("--table-name", type=str, default=None, help="PostgreSQL table name")
    parser.add_argument("--file", type=str, default=None, help="Single file to ingest (filename or path)")
    parser.add_argument("--no-context", action="store_true", help="Disable context generation")
    parser.add_argument("--provider", type=str, choices=["ollama"], help="LLM provider (ollama only)")

    args = parser.parse_args()

    if args.provider:
        os.environ["LLM_PROVIDER"] = args.provider

    logger.info("=" * 60)
    logger.info("Docling Ingestion Pipeline (with page numbers)")
    logger.info("=" * 60)

    if args.file:
        logger.info(f"Single file mode: {args.file}")

    count = ingest_documents(
        data_dir=args.data_dir,
        table_name=args.table_name,
        generate_context=not args.no_context,
        single_file=args.file
    )

    logger.info("=" * 60)
    logger.info(f"Complete! Total nodes: {count}")
    logger.info("=" * 60)
