"""
DocuSwarm A2A Executor

Custom AgentExecutor that wraps the DocuSwarm multi-agent QA system
for the Nasiko A2A protocol.
"""

import logging
import json
from typing import Optional

from a2a.server.agent_execution import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    AgentCard,
    TaskState,
    TextPart,
    UnsupportedOperationError,
)
from a2a.utils.errors import ServerError

from pipeline.orchestrator import Orchestrator
from task1_chunking.storage.chromadb_manager import ChromaDBManager
from utils.logging_utils import setup_logging

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class DocuSwarmExecutor(AgentExecutor):
    """
    An AgentExecutor that runs the DocuSwarm multi-agent QA system.

    This executor wraps the LangGraph-based orchestrator and exposes it
    via the A2A protocol for deployment on Nasiko.
    """

    def __init__(
        self,
        card: AgentCard,
        config_path: Optional[str] = None,
    ):
        """
        Initialize the DocuSwarm executor.

        Args:
            card: The A2A AgentCard describing this agent
            config_path: Optional path to configuration file
        """
        self._card = card
        self.config_path = config_path
        self.orchestrator: Optional[Orchestrator] = None
        self.db_manager: Optional[ChromaDBManager] = None
        self._initialized = False

        # Setup logging
        setup_logging()
        logger.info("DocuSwarmExecutor created")

    def _ensure_initialized(self) -> None:
        """Lazily initialize the orchestrator and check ChromaDB status."""
        if self._initialized:
            return

        logger.info("Initializing DocuSwarm orchestrator...")

        # Initialize ChromaDB manager
        self.db_manager = ChromaDBManager()

        # Check if documents are indexed
        stats = self.db_manager.get_collection_stats()
        if stats.get("count", 0) == 0:
            logger.warning("ChromaDB is empty - documents need to be preprocessed")
            # We'll handle this gracefully in the query response
        else:
            logger.info(f"ChromaDB ready with {stats['count']} chunks")

        # Initialize orchestrator
        self.orchestrator = Orchestrator(config_path=self.config_path)

        self._initialized = True
        logger.info("DocuSwarm initialization complete")

    async def _process_request(
        self,
        message_text: str,
        context: RequestContext,
        task_updater: TaskUpdater,
    ) -> None:
        """
        Process a user query through the DocuSwarm pipeline.

        Args:
            message_text: The user's query text
            context: A2A request context
            task_updater: Task status updater
        """
        try:
            # Ensure orchestrator is initialized
            self._ensure_initialized()

            # Check if ChromaDB has documents
            stats = self.db_manager.get_collection_stats()
            if stats.get("count", 0) == 0:
                # No documents indexed - return helpful message
                response_text = (
                    "The document index is currently empty. "
                    "Please ensure the Amazon 10-K reports have been preprocessed "
                    "before querying. You can trigger preprocessing by sending: "
                    "'preprocess documents'"
                )
                await task_updater.add_artifact([TextPart(text=response_text)])
                await task_updater.complete()
                return

            # Check for preprocessing command
            if message_text.lower().strip() in [
                "preprocess documents",
                "preprocess",
                "index documents",
                "rebuild index",
            ]:
                await self._handle_preprocessing(task_updater)
                return

            # Update status to show we're working
            await task_updater.update_status(
                TaskState.working,
                message=task_updater.new_agent_message(
                    [TextPart(text="Processing your financial query...")]
                ),
            )

            # Use session_id as thread_id for conversation memory
            thread_id = context.context_id or "default"

            # Process query through DocuSwarm orchestrator
            logger.info(f"Processing query: {message_text[:100]}...")
            result = self.orchestrator.process_query(message_text, thread_id=thread_id)

            # Format response
            response_text = self._format_response(result)

            # Send response
            await task_updater.add_artifact([TextPart(text=response_text)])
            await task_updater.complete()

            logger.info("Query processing complete")

        except Exception as e:
            logger.error(f"Error processing request: {e}", exc_info=True)
            error_text = (
                f"Sorry, an error occurred while processing your query: {str(e)}"
            )
            await task_updater.add_artifact([TextPart(text=error_text)])
            await task_updater.complete()

    async def _handle_preprocessing(self, task_updater: TaskUpdater) -> None:
        """
        Handle document preprocessing request.

        Args:
            task_updater: Task status updater
        """
        try:
            await task_updater.update_status(
                TaskState.working,
                message=task_updater.new_agent_message(
                    [TextPart(text="Starting document preprocessing...")]
                ),
            )

            # Import preprocessing modules
            from task1_chunking.parsers.pymupdf_parser import PyMuPDFParser
            from task1_chunking.chunkers.multimodal_chunker import MultimodalChunker
            from pathlib import Path

            # Reset collection
            self.db_manager.reset_collection()

            # Find PDF files
            data_dir = Path("data/Amazon")
            pdf_files = list(data_dir.glob("*.pdf"))

            if not pdf_files:
                await task_updater.add_artifact(
                    [TextPart(text="No PDF files found in data/Amazon directory.")]
                )
                await task_updater.complete()
                return

            # Process each PDF
            parser = PyMuPDFParser()
            chunker = MultimodalChunker()

            processed = 0
            for pdf_file in pdf_files:
                try:
                    logger.info(f"Processing: {pdf_file.name}")

                    # Parse document
                    parsed_data = parser.parse_document(str(pdf_file))

                    # Chunk document
                    chunks = chunker.chunk_document(parsed_data)

                    # Store in ChromaDB
                    self.db_manager.add_chunks(chunks)

                    processed += 1

                except Exception as e:
                    logger.error(f"Failed to process {pdf_file.name}: {e}")

            # Get final stats
            stats = self.db_manager.get_collection_stats()

            response = (
                f"Preprocessing complete!\n"
                f"- Documents processed: {processed}/{len(pdf_files)}\n"
                f"- Total chunks indexed: {stats['count']}\n"
                f"You can now ask questions about Amazon's 10-K reports (2015-2022)."
            )

            await task_updater.add_artifact([TextPart(text=response)])
            await task_updater.complete()

        except Exception as e:
            logger.error(f"Preprocessing failed: {e}", exc_info=True)
            await task_updater.add_artifact(
                [TextPart(text=f"Preprocessing failed: {str(e)}")]
            )
            await task_updater.complete()

    def _format_response(self, result: dict) -> str:
        """
        Format the orchestrator result into a user-friendly response.

        Args:
            result: Result dictionary from orchestrator

        Returns:
            Formatted response string
        """
        parts = []

        # Main answer
        answer = result.get("final_answer", "No answer generated")
        parts.append(answer)

        # Add confidence score
        confidence = result.get("confidence_score", 0.0)
        if confidence > 0:
            parts.append(f"\n\n[Confidence: {confidence:.0%}]")

        # Add metadata summary if available
        metadata = result.get("metadata", {})
        if metadata:
            meta_parts = []
            if metadata.get("num_chunks_retrieved", 0) > 0:
                meta_parts.append(
                    f"Sources: {metadata['num_chunks_retrieved']} document sections"
                )
            if metadata.get("num_tables_extracted", 0) > 0:
                meta_parts.append(f"Tables: {metadata['num_tables_extracted']}")
            if metadata.get("calculations_performed"):
                meta_parts.append("Calculations performed")
            if metadata.get("web_search_performed"):
                meta_parts.append("Web search included")

            if meta_parts:
                parts.append(f"\n[{' | '.join(meta_parts)}]")

        # Note any errors
        errors = result.get("errors", [])
        if errors:
            parts.append(f"\n\nNote: {len(errors)} warning(s) during processing.")

        return "".join(parts)

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """
        Execute the agent for an incoming A2A request.

        Args:
            context: Request context with message and session info
            event_queue: Queue for sending events back to caller
        """
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)

        # Submit task if new
        if not context.current_task:
            await updater.submit()
        await updater.start_work()

        # Extract text from message parts
        message_text = ""
        for part in context.message.parts:
            if isinstance(part.root, TextPart):
                message_text += part.root.text

        await self._process_request(message_text, context, updater)
        logger.debug("[DocuSwarm] execute exiting")

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Handle task cancellation (not fully implemented)."""
        raise ServerError(error=UnsupportedOperationError())
