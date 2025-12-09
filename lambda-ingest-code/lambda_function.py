import json
import os
import boto3
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

# Environment variables
MONGODB_URI = os.environ.get('MONGODB_URI')
OPENAI_API_KEY = os.environ.get('OPENAI_API_KEY')
DB_NAME = "bookLibrary"
COLLECTION_NAME = "chunks"
VECTOR_INDEX_NAME = "vector_index"

# S3 client
s3 = boto3.client('s3')

def lambda_handler(event, context):
    """
    Lambda handler triggered by S3 upload
    
    Event structure:
    {
        "Records": [{
            "s3": {
                "bucket": {"name": "my-bucket"},
                "object": {"key": "books/mybook.pdf"}
            }
        }]
    }
    """
    try:
        # Get bucket and key from event
        record = event['Records'][0]
        bucket = record['s3']['bucket']['name']
        key = record['s3']['object']['key']
        
        print(f"Processing file: {key} from bucket: {bucket}")
        
        # Check if it's a PDF
        if not key.lower().endswith('.pdf'):
            print(f"Skipping non-PDF file: {key}")
            return {
                'statusCode': 200,
                'body': json.dumps('Not a PDF file, skipping')
            }
        
        # Download file to /tmp (only writable directory in Lambda)
        tmp_file = f"/tmp/{Path(key).name}"
        print(f"Downloading to {tmp_file}")
        s3.download_file(bucket, key, tmp_file)
        
        # Load and split PDF
        print("Loading PDF...")
        loader = PyPDFLoader(tmp_file)
        pages = loader.load()
        print(f"Loaded {len(pages)} pages")
        
        # Split into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(pages)
        print(f"Created {len(chunks)} chunks")
        
        # Add source filename to metadata
        filename = Path(key).name
        for chunk in chunks:
            chunk.metadata["source"] = filename
        
        # Initialize embeddings
        embeddings = OpenAIEmbeddings(
            model="text-embedding-3-small",
            openai_api_key=OPENAI_API_KEY
        )
        
        # Connect to MongoDB
        client = MongoClient(MONGODB_URI)
        collection = client[DB_NAME][COLLECTION_NAME]
        
        # Store in MongoDB with embeddings
        print("Generating embeddings and storing in MongoDB...")
        vector_store = MongoDBAtlasVectorSearch.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection=collection,
            index_name=VECTOR_INDEX_NAME
        )
        
        print(f"Successfully ingested {len(chunks)} chunks from {filename}")
        
        # Cleanup
        client.close()
        os.remove(tmp_file)
        
        return {
            'statusCode': 200,
            'body': json.dumps({
                'message': f'Successfully processed {filename}',
                'chunks': len(chunks)
            })
        }
        
    except Exception as e:
        print(f"Error: {str(e)}")
        return {
            'statusCode': 500,
            'body': json.dumps({
                'error': str(e)
            })
        }
