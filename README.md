# Local RAG

This project provides a local Retrieval-Augmented Generation (RAG) system with both backend and frontend components.

## Project Structure

- `backend/`: Python backend for handling data processing, vector database, and API endpoints.
- `frontend/`: Python frontend for user interaction.
- `vector_db/`: Stores vector database files (auto-generated, ignored by git).
- `docker-compose.yaml`: Orchestrates backend and frontend services using Docker.

## Getting Started

1. **Clone the repository**
2. **Install dependencies**
   - For backend: `pip install -r backend/requirements.txt`
   - For frontend: `pip install -r frontend/requirements.txt`
3. **Run with Docker**
   - `docker-compose up --build`

## Development

- Backend and frontend are both Python-based.
- Vector database files are stored in `vector_db/` and are ignored by git.

## License

MIT
