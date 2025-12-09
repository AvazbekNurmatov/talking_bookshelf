# Books Pro - AI-Powered Book Library Search & Chat System

A sophisticated AI-powered system that allows you to ingest PDF books, create embeddings, and have intelligent conversations with your book library using hybrid search (vector + keyword) and LLM-powered Q&A.

## Project Overview

**Books Pro** enables users to:
- 📚 Ingest PDF books into a searchable database
- 🔍 Perform hybrid searches combining vector and keyword search using Reciprocal Rank Fusion (RRF)
- 💬 Have natural conversations with an AI assistant that answers questions based on book content
- ☁️ Deploy the search functionality to AWS Lambda with a web interface

## Key Features

### 1. **Document Ingestion Pipeline** (`ingest.py`)
   - Loads PDF files from the `books/` directory
   - Splits documents into chunks (1000 chars with 200 char overlap)
   - Generates vector embeddings using OpenAI's text-embedding-3-small model
   - Stores embeddings and metadata in MongoDB Atlas

### 2. **Hybrid Search System** (`search.py`)
   - Implements Reciprocal Rank Fusion (RRF) combining:
     - Vector similarity search (semantic understanding)
     - Full-text keyword search (exact matches)
   - Ranks results by combined RRF score
   - Provides context-aware retrieval for AI responses

### 3. **Interactive Chat Interface** (`search.py`)
   - Ask questions about your books
   - Maintains conversation history for context-aware responses
   - Uses GPT-4o-mini for intelligent, natural answers
   - Returns relevant excerpts with source attribution

### 4. **AWS Lambda API** (`lambda_function.py`)
   - RESTful API endpoints for:
     - `/list-type` - List all books in S3 bucket
     - Dynamic routes - Get signed URLs for book downloads
   - CORS-enabled for web frontend integration
   - Integrates with Amazon S3 for book storage

## Technology Stack

### Core Libraries
- **LangChain** - LLM orchestration and document processing
  - `langchain-core` - Core abstractions
  - `langchain-community` - Community integrations
  - `langchain-openai` - OpenAI models
  - `langchain-mongodb` - MongoDB vector store
  - `langchain-text-splitters` - Document chunking

### AI & Embeddings
- **OpenAI**
  - GPT-4o-mini for conversational AI
  - text-embedding-3-small for vector embeddings (1536 dimensions)

### Database
- **MongoDB Atlas** with Vector Search
  - Stores document chunks with embeddings
  - Supports vector similarity search
  - Full-text search indexes for keyword matching

### Infrastructure
- **AWS Services**
  - Lambda - Serverless API backend
  - API Gateway - REST API endpoints
  - S3 - Book storage

### Python Dependencies
- `pymongo` - MongoDB driver
- `pypdf` - PDF document loading
- `python-dotenv` - Environment configuration
- `httpx` - HTTP client (via LangChain)
- `aiohttp` - Async HTTP (via dependencies)

## Architecture

```
PDF Books
    ↓
[Document Loader] (PyPDFLoader)
    ↓
[Text Splitter] (RecursiveCharacterTextSplitter)
    ↓
[Embeddings] (OpenAI text-embedding-3-small)
    ↓
MongoDB Atlas (Vector Store + Full-Text Index)
    ↓
[Hybrid Search] (Vector Search + Keyword Search + RRF)
    ↓
[LLM] (GPT-4o-mini) → Natural Language Answers
```

## Setup & Usage

### Prerequisites
- Python 3.8+
- OpenAI API key
- MongoDB Atlas account (with Vector Search enabled)
- AWS account (for Lambda deployment)

### Configuration
Create a `.env` file:
```
MONGODB_URI=mongodb+srv://user:password@cluster.mongodb.net/
OPENAI_API_KEY=sk-...
```

### Installation
```bash
pip install -r requirements.txt
```

### Usage

**1. Ingest Books**
```bash
python ingest.py
```
Place PDF files in the `books/` folder, then run the script to process and store them.

**2. Interactive Chat**
```bash
python search.py
```
Start a conversation with your book library. Type questions and get AI-powered answers.

**3. Deploy to AWS Lambda**
- Package the code in `lambda-chat-code/` or `lambda-ingest-code/`
- Create Lambda Layer with dependencies in `lambda-layer/`
- Deploy via AWS Console or CLI

## API Endpoints (Lambda)

- **GET** `/?list-type=true` - List all books
- **GET** `/path/to/book.pdf` - Get signed URL for book download

API URL: `https://o90w8bpqgd.execute-api.us-east-1.amazonaws.com`

## Project Structure

```
books_pro/
├── ingest.py              # Document ingestion pipeline
├── search.py              # Hybrid search & chat interface
├── lambda_function.py     # AWS Lambda API handler
├── requirements.txt       # Python dependencies
├── books/                 # PDF book storage (local)
├── lambda-chat-code/      # Lambda function for chat
├── lambda-ingest-code/    # Lambda function for ingestion
├── lambda-layer/          # Lambda layer with dependencies
└── README.md             # This file
```

## Example Queries

- "What detective methods does Sherlock Holmes use?"
- "Who is a disbeliever in the story?"
- "Summarize the main themes in this book"
- "Find passages about technology and innovation"

---

*Built with LangChain, OpenAI, MongoDB, and AWS*
