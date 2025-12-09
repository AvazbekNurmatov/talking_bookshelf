import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

# Load environment variables
load_dotenv()

# Configuration
MONGODB_URI = os.getenv("MONGODB_URI")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
DB_NAME = "bookLibrary"
COLLECTION_NAME = "chunks"
VECTOR_INDEX_NAME = "vector_index"
TEXT_INDEX_NAME = "default"


def validate_environment():
    """Check if all required environment variables are set"""
    if not MONGODB_URI:
        raise ValueError("MONGODB_URI not found in .env file")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found in .env file")


def setup_search():
    """Initialize the search system"""
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    client = MongoClient(MONGODB_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    vector_store = MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=embeddings,
        index_name=VECTOR_INDEX_NAME,
        text_key="text",
        embedding_key="embedding"
    )

    return vector_store, client


def hybrid_search(vector_store, client, query, k=5):
    """Hybrid search using both vector and keyword search with RRF"""
    # Get vector search results
    vector_results = vector_store.similarity_search_with_score(query, k=k * 2)

    # Get keyword search results
    collection = client[DB_NAME][COLLECTION_NAME]
    pipeline = [
        {
            "$search": {
                "index": TEXT_INDEX_NAME,
                "text": {
                    "query": query,
                    "path": "text"
                }
            }
        },
        {
            "$limit": k * 2
        },
        {
            "$project": {
                "_id": 1,
                "text": 1,
                "metadata": 1,
                "score": {"$meta": "searchScore"}
            }
        }
    ]

    keyword_results = list(collection.aggregate(pipeline))

    # Simple RRF: combine results
    doc_scores = {}

    # Add vector search scores (rank-based)
    for rank, (doc, score) in enumerate(vector_results, 1):
        doc_id = str(doc.metadata.get('_id', doc.page_content[:50]))
        doc_scores[doc_id] = {
            'vector_rank': rank,
            'keyword_rank': None,
            'content': doc.page_content,
            'metadata': doc.metadata
        }

    # Add keyword search scores (rank-based)
    for rank, result in enumerate(keyword_results, 1):
        doc_id = str(result.get('_id', result.get('text', '')[:50]))
        if doc_id in doc_scores:
            doc_scores[doc_id]['keyword_rank'] = rank
        else:
            doc_scores[doc_id] = {
                'vector_rank': None,
                'keyword_rank': rank,
                'content': result.get('text', ''),
                'metadata': result.get('metadata', {})
            }

    # Calculate RRF scores
    for doc_id, data in doc_scores.items():
        rrf_score = 0
        if data['vector_rank']:
            rrf_score += 1.0 / (data['vector_rank'] + 60)
        if data['keyword_rank']:
            rrf_score += 1.0 / (data['keyword_rank'] + 60)
        data['rrf_score'] = rrf_score

    # Sort by RRF score and get top k
    sorted_results = sorted(doc_scores.items(),
                            key=lambda x: x[1]['rrf_score'],
                            reverse=True)[:k]

    # Return in format suitable for ChatGPT
    return [(data['content'], data['metadata']) for doc_id, data in sorted_results]


def ask_ai(vector_store, client, question, conversation_history=None):
    """Get AI answer based on book content"""
    # Get top 5 most relevant chunks using hybrid search
    results = hybrid_search(vector_store, client, question, k=5)

    if not results:
        return {
            'answer': "I don't have enough information in the book library to answer that question. Could you try rephrasing or asking something else?",
            'messages': []
        }

    # Build context from search results
    context_parts = []

    for i, (content, metadata) in enumerate(results, 1):
        source = metadata.get('source', 'Unknown')
        page = metadata.get('page', 'N/A')
        context_parts.append(f"[Excerpt {i} from {source}, page {page}]:\n{content}\n")

    context = "\n".join(context_parts)

    # Create the prompt for ChatGPT
    system_prompt = """You are a helpful and knowledgeable AI assistant that answers questions based on books in the library.

Your style:
- Be conversational, natural, and friendly
- Answer questions thoroughly but concisely
- Use information from the provided book excerpts
- If the excerpts don't contain enough information, say so honestly
- Don't mention "the context" or "the excerpts" - just answer naturally as if you've read the books
- Never make up information that isn't in the excerpts

Remember: You're having a natural conversation, not writing a research paper."""

    user_prompt = f"""Based on these excerpts from the book library:

{context}

Question: {question}

Please provide a helpful answer."""

    # Initialize ChatGPT
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=OPENAI_API_KEY
    )

    # Build messages
    messages = [
        {"role": "system", "content": system_prompt}
    ]

    # Add conversation history if exists
    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_prompt})

    # Get response from ChatGPT
    response = llm.invoke(messages)
    answer = response.content

    return {
        'answer': answer,
        'messages': messages + [{"role": "assistant", "content": answer}]
    }


def chat():
    """Main chat interface"""
    print("\n" + "=" * 80)
    print("💬 Chat with Your Book Library")
    print("=" * 80)
    print("\nAsk me anything about your books! I'll answer based on what I find.")
    print("\nCommands:")
    print("  • Type your question and press Enter")
    print("  • Type 'new' to start a fresh conversation")
    print("  • Type 'exit' or 'quit' to stop")
    print("=" * 80 + "\n")

    conversation_history = []

    while True:
        question = input("You: ").strip()

        if question.lower() in ['exit', 'quit', 'q']:
            print("\n👋 Goodbye! Happy reading!")
            break

        if question.lower() == 'new':
            conversation_history = []
            print("\n🔄 Started a new conversation!\n")
            continue

        if not question:
            continue

        try:
            # Show thinking indicator
            print("\n💭 Thinking...", end="\r")

            result = ask_ai(vector_store, client, question, conversation_history)

            # Clear thinking indicator and show answer
            print(" " * 20, end="\r")  # Clear the line
            print(f"\nAI: {result['answer']}\n")

            # Update conversation history
            if result['messages']:
                conversation_history = result['messages']

        except Exception as e:
            print(f"\n❌ Oops, something went wrong: {str(e)}\n")


def main():
    """Initialize and start chat"""
    global vector_store, client

    try:
        # Validate environment
        validate_environment()

        # Setup search
        print("🔧 Connecting to book library...")
        vector_store, client = setup_search()

        # Check for books
        collection = client[DB_NAME][COLLECTION_NAME]
        count = collection.count_documents({})

        if count == 0:
            print("\n⚠️  No books found in the library.")
            print("Please run ingest.py first to add some books!\n")
            return

        print(f"✅ Connected! Found {count} text chunks from your books.\n")

        # Start chat
        chat()

        # Cleanup
        client.close()

    except Exception as e:
        print(f"\n❌ Error starting the system: {str(e)}")
        raise


if __name__ == "__main__":
    main()