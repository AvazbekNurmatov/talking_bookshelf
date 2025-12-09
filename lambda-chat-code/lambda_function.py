import json
import os
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

# Environment variables (set in Lambda configuration)
MONGODB_URI = os.environ.get('MONGODB_URI')
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
DB_NAME = "bookLibrary"
COLLECTION_NAME = "chunks"
VECTOR_INDEX_NAME = "vector_index"
TEXT_INDEX_NAME = "default"

# Global variables for connection reuse (Lambda optimization)
vector_store = None
mongo_client = None

def get_connections():
    """Get or create persistent connections"""
    global vector_store, mongo_client
    
    if vector_store is None or mongo_client is None:
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=OPENAI_API_KEY
        )
        
        mongo_client = MongoClient(MONGODB_URI)
        collection = mongo_client[DB_NAME][COLLECTION_NAME]
        
        vector_store = MongoDBAtlasVectorSearch(
            collection=collection,
            embedding=embeddings,
            index_name=VECTOR_INDEX_NAME,
            text_key="text",
            embedding_key="embedding"
        )
    
    return vector_store, mongo_client

def hybrid_search(vector_store, client, query, k=5):
    """Hybrid search using both vector and keyword search with RRF"""
    vector_results = vector_store.similarity_search_with_score(query, k=k*2)
    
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
        {"$limit": k*2},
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
    
    doc_scores = {}
    
    for rank, (doc, score) in enumerate(vector_results, 1):
        doc_id = str(doc.metadata.get('_id', doc.page_content[:50]))
        doc_scores[doc_id] = {
            'vector_rank': rank,
            'keyword_rank': None,
            'content': doc.page_content,
            'metadata': doc.metadata
        }
    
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
    
    for doc_id, data in doc_scores.items():
        rrf_score = 0
        if data['vector_rank']:
            rrf_score += 1.0 / (data['vector_rank'] + 60)
        if data['keyword_rank']:
            rrf_score += 1.0 / (data['keyword_rank'] + 60)
        data['rrf_score'] = rrf_score
    
    sorted_results = sorted(doc_scores.items(), 
                           key=lambda x: x[1]['rrf_score'], 
                           reverse=True)[:k]
    
    return [(data['content'], data['metadata']) for doc_id, data in sorted_results]

def get_ai_response(question, conversation_history=None):
    """Get AI answer based on book content"""
    vector_store, client = get_connections()
    
    results = hybrid_search(vector_store, client, question, k=5)
    
    if not results:
        return {
            'answer': "I don't have enough information in the book library to answer that question. Could you try rephrasing or asking something else?",
            'conversation_history': conversation_history or []
        }
    
    context_parts = []
    for i, (content, metadata) in enumerate(results, 1):
        source = metadata.get('source', 'Unknown')
        page = metadata.get('page', 'N/A')
        context_parts.append(f"[Excerpt {i} from {source}, page {page}]:\n{content}\n")
    
    context = "\n".join(context_parts)
    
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
    
    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.7,
        openai_api_key=OPENAI_API_KEY
    )
    
    messages = [{"role": "system", "content": system_prompt}]
    
    if conversation_history:
        messages.extend(conversation_history)
    
    messages.append({"role": "user", "content": user_prompt})
    
    response = llm.invoke(messages)
    answer = response.content
    
    new_history = messages + [{"role": "assistant", "content": answer}]
    
    return {
        'answer': answer,
        'conversation_history': new_history
    }

def lambda_handler(event, context):
    """
    Lambda handler for chat requests
    
    Expected event format:
    {
        "question": "What detective methods does Holmes use?",
        "conversation_history": [...] (optional)
    }
    """
    try:
        # Parse request body
        if 'body' in event:
            body = json.loads(event['body']) if isinstance(event['body'], str) else event['body']
        else:
            body = event
        
        question = body.get('question', '').strip()
        conversation_history = body.get('conversation_history', [])
        
        if not question:
            return {
                'statusCode': 400,
                'headers': {
                    'Content-Type': 'application/json',
                    'Access-Control-Allow-Origin': '*',
                    'Access-Control-Allow-Headers': 'Content-Type',
                    'Access-Control-Allow-Methods': 'POST, OPTIONS'
                },
                'body': json.dumps({
                    'error': 'Question is required'
                })
            }
        
        # Get AI response
        result = get_ai_response(question, conversation_history)
        
        # Return response
        return {
            'statusCode': 200,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*',
                'Access-Control-Allow-Headers': 'Content-Type',
                'Access-Control-Allow-Methods': 'POST, OPTIONS'
            },
            'body': json.dumps({
                'answer': result['answer'],
                'conversation_history': result['conversation_history']
            })
        }
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return {
            'statusCode': 500,
            'headers': {
                'Content-Type': 'application/json',
                'Access-Control-Allow-Origin': '*'
            },
            'body': json.dumps({
                'error': str(e)
            })
        }
