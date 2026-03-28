"""
DocuSwarm Toolset

Provides tools for the DocuSwarm financial QA agent.
This module exposes the core functionality as callable tools
that can be used by the A2A executor.
"""

import logging
from typing import Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class DocuSwarmToolset:
    """
    Toolset for DocuSwarm financial document QA system.

    Provides tools for:
    - Answering financial questions about 10-K reports
    - Preprocessing/indexing documents
    - Searching document collections
    - Getting system statistics
    """

    def __init__(self):
        """Initialize the toolset."""
        self._orchestrator = None
        self._db_manager = None
        self._initialized = False

    def _ensure_initialized(self) -> None:
        """Lazily initialize components."""
        if self._initialized:
            return

        from pipeline.orchestrator import Orchestrator
        from task1_chunking.storage.chromadb_manager import ChromaDBManager
        from utils.logging_utils import setup_logging

        setup_logging()
        self._db_manager = ChromaDBManager()
        self._orchestrator = Orchestrator()
        self._initialized = True
        logger.info("DocuSwarmToolset initialized")

    async def answer_financial_question(
        self, query: str, thread_id: str = "default"
    ) -> str:
        """
        Answer a question about Amazon's 10-K financial reports.

        This tool uses a multi-agent system to:
        - Retrieve relevant document sections
        - Extract data from tables
        - Perform calculations if needed
        - Search the web for context if necessary
        - Synthesize a comprehensive answer

        Args:
            query: The financial question to answer (e.g., "What was Amazon's revenue in 2022?")
            thread_id: Session ID for conversation memory (optional)

        Returns:
            str: The answer to the question with supporting details
        """
        try:
            self._ensure_initialized()

            # Check if documents are indexed
            stats = self._db_manager.get_collection_stats()
            if stats.get("count", 0) == 0:
                return (
                    "Error: No documents are indexed. "
                    "Please run 'preprocess_documents' first to index the 10-K reports."
                )

            # Process query
            result = self._orchestrator.process_query(query, thread_id=thread_id)

            # Format response
            answer = result.get("final_answer", "Unable to generate answer")
            confidence = result.get("confidence_score", 0.0)

            response = f"{answer}\n\n[Confidence: {confidence:.0%}]"

            return response

        except Exception as e:
            logger.error(f"Error answering question: {e}", exc_info=True)
            return f"Error processing query: {str(e)}"

    async def preprocess_documents(
        self, directory: str = "data/Amazon", reset: bool = True
    ) -> str:
        """
        Preprocess and index PDF documents for the QA system.

        This tool parses PDF files, chunks the content, generates embeddings,
        and stores them in ChromaDB for retrieval.

        Args:
            directory: Path to directory containing PDF files (default: data/Amazon)
            reset: Whether to clear existing index before processing (default: True)

        Returns:
            str: Summary of preprocessing results
        """
        try:
            self._ensure_initialized()

            from task1_chunking.parsers.pymupdf_parser import PyMuPDFParser
            from task1_chunking.chunkers.multimodal_chunker import MultimodalChunker

            data_dir = Path(directory)
            if not data_dir.exists():
                return f"Error: Directory not found: {directory}"

            pdf_files = list(data_dir.glob("*.pdf"))
            if not pdf_files:
                return f"Error: No PDF files found in {directory}"

            # Reset collection if requested
            if reset:
                self._db_manager.reset_collection()

            # Initialize processors
            parser = PyMuPDFParser()
            chunker = MultimodalChunker()

            processed = 0
            failed = 0
            total_chunks = 0

            for pdf_file in pdf_files:
                try:
                    logger.info(f"Processing: {pdf_file.name}")

                    # Parse
                    parsed_data = parser.parse_document(str(pdf_file))

                    # Chunk
                    chunks = chunker.chunk_document(parsed_data)
                    total_chunks += len(chunks)

                    # Store
                    self._db_manager.add_chunks(chunks)

                    processed += 1

                except Exception as e:
                    logger.error(f"Failed to process {pdf_file.name}: {e}")
                    failed += 1

            return (
                f"Preprocessing complete!\n"
                f"- Documents processed: {processed}\n"
                f"- Documents failed: {failed}\n"
                f"- Total chunks indexed: {total_chunks}\n"
                f"Ready to answer questions about Amazon 10-K reports."
            )

        except Exception as e:
            logger.error(f"Preprocessing failed: {e}", exc_info=True)
            return f"Preprocessing failed: {str(e)}"

    async def search_documents(self, query: str, num_results: int = 5) -> str:
        """
        Search the document collection for relevant passages.

        This tool performs semantic search on the indexed documents
        without running the full agent pipeline.

        Args:
            query: Search query text
            num_results: Number of results to return (default: 5)

        Returns:
            str: Relevant document passages
        """
        try:
            self._ensure_initialized()

            # Check if documents are indexed
            stats = self._db_manager.get_collection_stats()
            if stats.get("count", 0) == 0:
                return "Error: No documents indexed. Run 'preprocess_documents' first."

            # Perform search
            results = self._db_manager.query(query, n_results=num_results)

            if not results or not results.get("documents"):
                return "No relevant documents found."

            # Format results
            output_parts = [
                f"Found {len(results['documents'][0])} relevant passages:\n"
            ]

            for i, (doc, metadata) in enumerate(
                zip(results["documents"][0], results["metadatas"][0]), 1
            ):
                source = metadata.get("source", "Unknown")
                page = metadata.get("page", "N/A")
                output_parts.append(
                    f"\n--- Result {i} (Source: {source}, Page: {page}) ---"
                )
                output_parts.append(doc[:500] + "..." if len(doc) > 500 else doc)

            return "\n".join(output_parts)

        except Exception as e:
            logger.error(f"Search failed: {e}", exc_info=True)
            return f"Search failed: {str(e)}"

    async def get_system_stats(self) -> str:
        """
        Get statistics about the DocuSwarm system.

        Returns information about the indexed documents,
        ChromaDB collection, and system status.

        Returns:
            str: System statistics summary
        """
        try:
            self._ensure_initialized()

            stats = self._db_manager.get_collection_stats()

            return (
                f"DocuSwarm System Statistics:\n"
                f"- Collection: {stats.get('name', 'N/A')}\n"
                f"- Indexed chunks: {stats.get('count', 0)}\n"
                f"- Storage path: {stats.get('path', 'N/A')}\n"
                f"- Status: {'Ready' if stats.get('count', 0) > 0 else 'Empty - needs preprocessing'}"
            )

        except Exception as e:
            logger.error(f"Failed to get stats: {e}", exc_info=True)
            return f"Failed to get statistics: {str(e)}"

    def get_tools(self) -> dict[str, Any]:
        """
        Return dictionary of available tools for function calling.

        Returns:
            dict mapping tool names to this instance
        """
        return {
            "answer_financial_question": self,
            "preprocess_documents": self,
            "search_documents": self,
            "get_system_stats": self,
        }
