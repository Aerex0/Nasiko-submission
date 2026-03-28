"""
DocuSwarm A2A Agent Entry Point

This module initializes and runs the DocuSwarm financial QA agent
using the A2A (Agent-to-Agent) protocol for deployment on Nasiko.
"""

import logging
import os

import click
import uvicorn

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentSkill,
)
from dotenv import load_dotenv
from starlette.applications import Starlette

from docuswarm_executor import DocuSwarmExecutor

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


@click.command()
@click.option("--host", "host", default="localhost", help="Host to bind to")
@click.option("--port", "port", default=5000, help="Port to bind to")
def main(host: str, port: int):
    """Start the DocuSwarm A2A agent server."""

    # Verify required API keys are set
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError(
            "GROQ_API_KEY environment variable not set. "
            "Please set it to your Groq API key."
        )

    # Optional: Check for Tavily API key (used for web search)
    if not os.getenv("TAVILY_API_KEY"):
        logger.warning(
            "TAVILY_API_KEY not set. Web search functionality will be limited."
        )

    logger.info("Initializing DocuSwarm Financial QA Agent...")

    # Define agent skills
    financial_qa_skill = AgentSkill(
        id="financial_qa",
        name="Financial Question Answering",
        description=(
            "Answer questions about Amazon 10-K annual reports (2015-2022). "
            "Capable of retrieving financial data, extracting table information, "
            "performing calculations, and synthesizing comprehensive answers."
        ),
        tags=["finance", "10-K", "SEC", "amazon", "analysis"],
        examples=[
            "What was Amazon total net sales in 2022?",
            "Calculate the year-over-year revenue growth from 2020 to 2021",
            "What are the key risk factors mentioned in the 2022 report?",
            "Compare operating income between 2019 and 2020",
        ],
    )

    preprocessing_skill = AgentSkill(
        id="document_preprocessing",
        name="Document Preprocessing",
        description=(
            "Parse and index PDF documents for the QA system. "
            'Send "preprocess documents" to rebuild the index.'
        ),
        tags=["preprocessing", "indexing", "pdf"],
        examples=[
            "Preprocess documents",
            "Rebuild the document index",
        ],
    )

    # Create AgentCard
    agent_card = AgentCard(
        name="DocuSwarm Financial QA",
        description=(
            "Multi-agent question answering system for analyzing Amazon 10-K "
            "annual reports. Uses LangGraph orchestration with specialized agents "
            "for information retrieval, table extraction, calculations, "
            "web search, and answer synthesis."
        ),
        url=f"http://{host}:{port}/",
        version="1.0.0",
        default_input_modes=["text"],
        default_output_modes=["text"],
        capabilities=AgentCapabilities(streaming=True),
        skills=[financial_qa_skill, preprocessing_skill],
    )

    # Create DocuSwarm executor
    agent_executor = DocuSwarmExecutor(
        card=agent_card,
        config_path="configs/agents.yaml",
    )

    # Create request handler with task store
    request_handler = DefaultRequestHandler(
        agent_executor=agent_executor,
        task_store=InMemoryTaskStore(),
    )

    # Create A2A application
    a2a_app = A2AStarletteApplication(
        agent_card=agent_card,
        http_handler=request_handler,
    )

    # Create Starlette app with A2A routes
    routes = a2a_app.routes()
    app = Starlette(routes=routes)

    logger.info(f"Starting DocuSwarm agent on {host}:{port}")
    logger.info("Agent capabilities:")
    logger.info(f"  - Financial QA: Answer questions about Amazon 10-K reports")
    logger.info(f"  - Document Preprocessing: Index PDF documents")
    logger.info("")
    logger.info("Send 'preprocess documents' to index the Amazon 10-K PDFs")
    logger.info("Then ask financial questions about the reports!")

    # Run the server
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
