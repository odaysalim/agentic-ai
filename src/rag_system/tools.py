"""
Custom tools for the Agentic RAG system.
Embeddings always use Ollama (to match ingested data).
"""

import os
from urllib.parse import urlparse
from typing import Dict, Union, Any, Optional
import json

from llama_index.core import VectorStoreIndex
from llama_index.vector_stores.postgres import PGVectorStore
from llama_index.embeddings.ollama import OllamaEmbedding
from crewai.tools import tool

from ..config.settings import CONFIG, DATABASE_URL


def get_embedding_model():
    """
    Get the embedding model for retrieval.
    Always uses Ollama (mxbai-embed-large, 1024 dim) to match ingested data.
    """
    return OllamaEmbedding(
        model_name=CONFIG['ollama']['embedding_model'],
        base_url=CONFIG['ollama']['base_url'],
        request_timeout=120.0
    )


@tool("Document Retrieval Tool")
def document_retrieval_tool(query: Union[str, Dict[str, Any]], routing_info: Optional[str] = None) -> str:
    """
    Retrieves relevant context from a collection of documents using vector similarity search.
    Use this tool to search for information in indexed documents.

    Args:
        query: The search query string
        routing_info: Optional JSON string from Query Router Tool containing routing decision.
                     Format: {"route": "ariba|business_process|both", "justification": "..."}
                     If not provided, searches all documents.

    Returns:
        Formatted context with document chunks and source citations
    """
    try:
        # Debug: Log what we actually receive
        print(f"DEBUG: Tool received query parameter: {repr(query)}")
        print(f"DEBUG: Tool received routing_info: {repr(routing_info)}")

        # Handle CrewAI's parameter passing - extract actual query from different formats
        search_query = None
        route_decision = None

        if isinstance(query, str):
            search_query = query
        elif isinstance(query, dict):
            # CrewAI passes: {"description": "actual query", "type": "str"}
            if "description" in query:
                search_query = query["description"]
            elif "query" in query:
                search_query = query["query"]
            else:
                # Fallback: convert dict to string
                search_query = str(query)
        else:
            search_query = str(query)

        # Parse routing information if provided
        if routing_info:
            try:
                if isinstance(routing_info, str):
                    route_decision = json.loads(routing_info)
                elif isinstance(routing_info, dict):
                    route_decision = routing_info
                print(f"DEBUG: Parsed routing decision: {route_decision}")
            except json.JSONDecodeError:
                print(f"DEBUG: Failed to parse routing_info, searching all documents")
                route_decision = None

        # Validate we have a proper query string
        if not search_query or not isinstance(search_query, str):
            return "Error: No valid search query provided."

        # Check if we got a placeholder description instead of real query
        if search_query in ["The search query to find relevant documents", ""]:
            return "Error: Tool received schema placeholder instead of actual query."

        search_query = search_query.strip()
        print(f"DEBUG: Extracted search query: {repr(search_query)}")

        if not DATABASE_URL:
            return "Error: DATABASE_URL environment variable not set."

        db_url_parts = urlparse(DATABASE_URL)

        # Debug print parsed connection details (password masked)
        print(f"DEBUG: Parsed Postgres connection details - "
              f"host: {db_url_parts.hostname}, "
              f"port: {db_url_parts.port}, "
              f"database: {db_url_parts.path.lstrip('/')}, "
              f"user: {db_url_parts.username}")

        # Initialize the vector store with connection details and hybrid search enabled
        # Table name will be dynamically determined based on available tables
        table_name = os.getenv("VECTOR_TABLE_NAME", "rag_embeddings_openai")

        vector_store = PGVectorStore.from_params(
            host=db_url_parts.hostname,
            port=db_url_parts.port,
            database=db_url_parts.path.lstrip('/'),
            user=db_url_parts.username,
            password=db_url_parts.password,
            table_name=table_name,
            embed_dim=CONFIG['rag']['embed_dim'],
            hybrid_search=CONFIG['rag']['hybrid_search'],
            text_search_config="english",
        )
        print(f"DEBUG: Using vector table: {table_name}")

        # Get the configured embedding model
        embed_model = get_embedding_model()
        print(f"DEBUG: Using Ollama embeddings (mxbai-embed-large, 1024 dim)")

        # Create a LlamaIndex VectorStoreIndex object from the vector store
        index = VectorStoreIndex.from_vector_store(
            vector_store=vector_store,
            embed_model=embed_model
        )

        # Apply metadata filtering based on routing decision
        # Document patterns mapping for each route
        ROUTE_TO_DOCUMENTS = {
            "hr": ["HR Bylaws"],
            "infosec": ["Information Security", "Inforamation Security"],  # Handle potential typo
            "procurement_ariba": ["Procurement Manual (Ariba Aligned)"],
            "procurement_business": ["Procurement Manual (Business Process)"],
            "procurement_standards": ["Abu Dhabi Procurement Standards"],
            "procurement_all": [
                "Procurement Manual (Ariba Aligned)",
                "Procurement Manual (Business Process)",
                "Abu Dhabi Procurement Standards"
            ],
            "all": None,  # No filtering - search everything
        }

        document_patterns = None
        if route_decision:
            route = route_decision.get("route", "all")
            document_patterns = ROUTE_TO_DOCUMENTS.get(route)

            if document_patterns:
                print(f"DEBUG: Applying document filter for route '{route}': {document_patterns}")
            else:
                print(f"DEBUG: Route '{route}' - searching all documents")
        else:
            print(f"DEBUG: No routing info - searching all documents")

        # Create a query engine with hybrid search mode
        query_engine = index.as_query_engine(
            vector_store_query_mode="hybrid" if CONFIG['rag']['hybrid_search'] else "default",
            similarity_top_k=CONFIG['rag']['retrieval_top_k'] * 2,  # Retrieve more for filtering
            sparse_top_k=CONFIG['rag']['sparse_top_k'] * 2 if CONFIG['rag']['hybrid_search'] else None
        )

        # Query using the configured search mode
        response = query_engine.query(search_query)
        all_nodes = response.source_nodes

        # Apply post-retrieval filtering if needed
        if document_patterns:
            retrieved_nodes = []
            for node in all_nodes:
                if hasattr(node, 'metadata') and node.metadata:
                    file_name = node.metadata.get('file_name', '')
                    file_path = node.metadata.get('file_path', '')

                    # Check if this node matches any of the document patterns
                    matches = any(
                        pattern in file_name or pattern in file_path
                        for pattern in document_patterns
                    )
                    if matches:
                        retrieved_nodes.append(node)

            # Limit to top_k after filtering
            retrieved_nodes = retrieved_nodes[:CONFIG['rag']['retrieval_top_k']]
            print(f"DEBUG: Filtered {len(all_nodes)} nodes to {len(retrieved_nodes)} matching patterns: {document_patterns}")
        else:
            retrieved_nodes = all_nodes[:CONFIG['rag']['retrieval_top_k']]

        if not retrieved_nodes:
            return "No relevant documents found for this query."

        # Format the retrieved context with source metadata and contextual information
        formatted_chunks = []
        sources_seen = set()

        for i, node in enumerate(retrieved_nodes, 1):
            content = node.get_content()

            # Extract source file information from metadata
            file_name = "Unknown source"
            page_num = ""
            context_info = ""

            if hasattr(node, 'metadata') and node.metadata:
                # File information
                file_name = node.metadata.get('source_file', node.metadata.get('file_name', 'Unknown file'))
                file_path = node.metadata.get('file_path', '')
                if file_path:
                    file_name = os.path.basename(file_path)
                sources_seen.add(file_name)

                # Page number information (if available)
                page_num = node.metadata.get('page_number', node.metadata.get('page_label', ''))

                # Contextual information (if available from contextual RAG)
                context = node.metadata.get('context', '')
                if context:
                    context_info = f"**Section Context:** {context}\n"

            # Format chunk with clear, extractable source info (no "Document Chunk X")
            page_line = f"**Page:** {page_num}\n" if page_num else ""
            formatted_chunk = f"---\n**Source:** {file_name}\n{page_line}{context_info}\n{content}\n---"
            formatted_chunks.append(formatted_chunk)

        context = "\n\n" + "="*50 + "\n\n".join(formatted_chunks)

        # Add a summary of sources at the end
        if sources_seen:
            context += "\n\n" + "="*50 + "\n\n**Sources Used:**\n" + "\n".join(f"- {source}" for source in sorted(sources_seen))

        return context

    except Exception as e:
        error_msg = f"Error retrieving documents: {str(e)}"
        print(f"ERROR: {error_msg}")
        import traceback
        traceback.print_exc()
        return error_msg
