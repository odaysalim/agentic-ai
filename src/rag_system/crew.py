import os
# Ensure telemetry is disabled before CrewAI runs
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import Crew, Process, Task
from .agents import document_router, retriever_synthesizer


def create_rag_crew(query: str):
    """
    Creates and configures a two-agent RAG crew to process a query.

    2-Agent Architecture (efficient for local Ollama):
    - Agent 1 (Document Router): Classifies query and determines which documents to search
    - Agent 2 (Retriever & Synthesizer): Retrieves from routed docs and synthesizes answer
    """

    # Task 1: Route the query to appropriate documents
    routing_task = Task(
        description=f"""Analyze this query and determine which document(s) should be searched:

Query: "{query}"

Based on the query content, output a JSON routing decision specifying:
- Which document source(s) to search
- The route category (hr, infosec, procurement_ariba, procurement_business, procurement_standards, procurement_all, or all)
- Brief justification

Remember: ONLY output the JSON routing decision. Do NOT retrieve documents or answer the query.""",
        expected_output="JSON object with 'route', 'documents', and 'justification' fields.",
        agent=document_router
    )

    # Task 2: Retrieve from routed documents and synthesize answer
    retrieval_synthesis_task = Task(
        description=f"""Using the routing decision from the Document Router:

1. Call the Document Retrieval Tool with:
   - query: "{query}"
   - routing_info: The JSON routing decision from the previous task

2. Review the retrieved chunks for relevance

3. Synthesize a comprehensive answer that:
   - Directly addresses the user's question
   - Uses ONLY information from the retrieved chunks
   - Cites sources with filenames and page numbers
   - Uses document terminology appropriately

Original Query: "{query}" """,
        expected_output="""A professional, well-structured response that:
- Directly answers the user's question
- Cites specific sources (filename, page, article/section)
- Uses appropriate document terminology
- Ends with a **Sources:** section listing all referenced documents""",
        agent=retriever_synthesizer,
        context=[routing_task]  # Uses output from routing_task
    )

    # Create the crew with a sequential process
    # Workflow: Router → Retriever & Synthesizer
    rag_crew = Crew(
        agents=[document_router, retriever_synthesizer],
        tasks=[routing_task, retrieval_synthesis_task],
        process=Process.sequential,
        verbose=False,
        tracing=False
    )

    return rag_crew
