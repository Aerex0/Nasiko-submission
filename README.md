# DocuSwarm Financial QA Agent

Multi-agent question answering system for analyzing Amazon 10-K annual reports, deployed as an A2A agent on Nasiko.

## Features

- **Financial Question Answering**: Answer questions about Amazon's 10-K reports (2015-2022)
- **Multi-Agent Architecture**: Specialized agents for retrieval, table extraction, calculations, web search, and synthesis
- **LangGraph Orchestration**: Dynamic agent routing based on query type
- **ChromaDB Vector Store**: Semantic search over document chunks
- **Groq LLM**: Fast inference with Llama 3.3 70B

## Quick Start

### Local Testing with Docker

```bash
# Build the image
docker build -t docuswarm-agent .

# Run with your API keys
docker run -p 5000:5000 \
  -e GROQ_API_KEY=your_groq_key \
  -e TAVILY_API_KEY=your_tavily_key \
  docuswarm-agent
```

### First-Time Setup

After starting the agent, send a preprocessing request to index the documents:

```bash
curl -X POST http://localhost:5000/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "1",
    "method": "message/send",
    "params": {
      "session_id": "setup",
      "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "preprocess documents"}],
        "messageId": "msg-1"
      }
    }
  }'
```

### Asking Questions

```bash
curl -X POST http://localhost:5000/ \
  -H "Content-Type: application/json" \
  -d '{
    "jsonrpc": "2.0",
    "id": "2",
    "method": "message/send",
    "params": {
      "session_id": "qa-session",
      "message": {
        "role": "user",
        "parts": [{"kind": "text", "text": "What was Amazon total net sales in 2022?"}],
        "messageId": "msg-2"
      }
    }
  }'
```

## Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GROQ_API_KEY` | Yes | Your Groq API key for LLM inference |
| `TAVILY_API_KEY` | No | Tavily API key for web search (optional) |

## Deployment to Nasiko

### Option 1: GitHub (Recommended)

1. Push the `deploy/` contents to a GitHub repository
2. Log into Nasiko dashboard
3. Navigate to "Add Agent" > "Connect GitHub"
4. Select your repository
5. Configure environment variables in dashboard

### Option 2: ZIP Upload

1. Create a ZIP of the `deploy/` directory
2. Log into Nasiko dashboard
3. Navigate to "Add Agent" > "Upload ZIP"
4. Upload and configure environment variables

## Project Structure

```
deploy/
├── src/
│   ├── __main__.py           # A2A entry point
│   ├── docuswarm_executor.py # Custom A2A executor
│   ├── docuswarm_toolset.py  # Tool definitions
│   ├── pipeline/             # Query orchestration
│   ├── task1_chunking/       # Document processing
│   ├── task2_agents/         # Multi-agent system
│   └── utils/                # Utilities
├── configs/                  # YAML configurations
├── data/Amazon/              # Source PDF files
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── AgentCard.json
```

## Tech Stack

- **LLM**: Groq (Llama 3.3 70B)
- **Agent Framework**: LangGraph
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence Transformers
- **PDF Parsing**: PyMuPDF
- **Web Search**: Tavily (optional)
- **A2A Protocol**: Nasiko A2A SDK

## License

MIT
