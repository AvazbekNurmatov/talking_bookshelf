import os
from dotenv import load_dotenv
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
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
BOOKS_FOLDER = "./books"


def validate_environment():
    """Check if all required environment variables are set"""
    if not MONGODB_URI:
        raise ValueError("MONGODB_URI not found in .env file")
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY not found in .env file")
    print("✅ Environment variables loaded successfully")


def get_pdf_files():
    """Get all PDF files from the books folder"""
    books_path = Path(BOOKS_FOLDER)

    if not books_path.exists():
        print(f"📁 Creating {BOOKS_FOLDER} folder...")
        books_path.mkdir(parents=True, exist_ok=True)
        print(f"⚠️  Please add PDF files to the '{BOOKS_FOLDER}' folder and run again")
        return []

    pdf_files = list(books_path.glob("*.pdf"))

    if not pdf_files:
        print(f"⚠️  No PDF files found in '{BOOKS_FOLDER}' folder")
        print(f"   Add some PDF books and run again!")
        return []

    print(f"📚 Found {len(pdf_files)} PDF file(s):")
    for pdf in pdf_files:
        print(f"   - {pdf.name}")

    return pdf_files


def load_and_split_pdf(pdf_path):
    """Load a PDF and split it into chunks"""
    print(f"\n📖 Processing: {pdf_path.name}")

    # Load PDF
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    print(f"   Loaded {len(pages)} pages")

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    chunks = text_splitter.split_documents(pages)
    print(f"   Created {len(chunks)} chunks")

    # Add source filename to metadata
    for chunk in chunks:
        chunk.metadata["source"] = pdf_path.name

    return chunks


def ingest_to_mongodb(chunks):
    """Embed chunks and store in MongoDB"""
    print(f"\n🔄 Embedding and storing {len(chunks)} chunks in MongoDB...")

    # Initialize embeddings (OpenAI text-embedding-3-small uses 1536 dimensions)
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )

    # Connect to MongoDB
    client = MongoClient(MONGODB_URI)
    collection = client[DB_NAME][COLLECTION_NAME]

    # Create vector store and add documents
    # This automatically generates embeddings and stores them
    vector_store = MongoDBAtlasVectorSearch.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection=collection,
        index_name=VECTOR_INDEX_NAME
    )

    print(f"✅ Successfully stored {len(chunks)} chunks in MongoDB")
    print(f"   Database: {DB_NAME}")
    print(f"   Collection: {COLLECTION_NAME}")

    # Show a sample document
    sample = collection.find_one()
    if sample:
        print(f"\n📄 Sample document structure:")
        print(f"   - text: {sample.get('text', '')[:100]}...")
        print(f"   - embedding dimensions: {len(sample.get('embedding', []))}")
        print(f"   - metadata: {sample.get('metadata', {})}")

    client.close()
    return vector_store


def main():
    """Main ingestion pipeline"""
    print("=" * 60)
    print("📚 BOOK INGESTION PIPELINE - DEMO MODE")
    print("=" * 60)

    try:
        # Step 1: Validate environment
        validate_environment()

        # Step 2: Get PDF files
        pdf_files = get_pdf_files()
        if not pdf_files:
            return

        # Step 3: Process each PDF
        all_chunks = []
        for pdf_path in pdf_files:
            chunks = load_and_split_pdf(pdf_path)
            all_chunks.extend(chunks)

        print(f"\n📊 Total chunks across all books: {len(all_chunks)}")

        # Step 4: Ingest to MongoDB
        ingest_to_mongodb(all_chunks)

        print("\n" + "=" * 60)
        print("🎉 INGESTION COMPLETE!")
        print("=" * 60)
        print("\n💡 Next steps:")
        print("   1. Check MongoDB Atlas to see your data")
        print("   2. Test hybrid search queries")
        print("   3. Deploy to Lambda when ready")

    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        raise


if __name__ == "__main__":
    main()