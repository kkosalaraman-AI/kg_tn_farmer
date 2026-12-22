from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# STEP 1: Load all 53 scheme documents
documents = []

for number in range(1, 54):

    loader = TextLoader(
        f"scheme_documents/scheme_{number}.txt",
        encoding="utf-8"
    )

    document = loader.load()[0]

    # Extract the original source URL
    lines = document.page_content.splitlines()

    source_url = lines[0].replace("Source URL: ", "").strip()

    # Store source URL in metadata
    document.metadata["source_url"] = source_url
    document.metadata["scheme_number"] = number

    # Remove unnecessary website header and footer
    text = document.page_content

    start = text.find("Concerned Department:")

    if start != -1:
        text = text[start:]

    end = text.find("Content owned and Maintained by:")

    if end != -1:
        text = text[:end]

    document.page_content = text

    documents.append(document)

# STEP 2: Display document count
print("Total documents loaded:", len(documents))

# STEP 3: Initialize text splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

# STEP 4: Split documents into chunks
chunks = splitter.split_documents(documents)

print("Total chunks created:", len(chunks))

# STEP 5: Display sample chunk and metadata
print("\n--- SAMPLE CHUNK ---\n")
print(chunks[0].page_content)

print("\n--- CHUNK METADATA ---\n")
print(chunks[0].metadata)

# STEP 6: Initialize Hugging Face embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"}
)

print("\nEmbedding model loaded successfully!")

# STEP 7: Generate embeddings and store in FAISS
vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

print("Embeddings generated successfully!")

# STEP 8: Save FAISS vector store locally
vector_store.save_local("faiss_index")

print("FAISS vector store saved successfully!")

# STEP 9: Display final validation results
print("\n--- VECTOR STORAGE SUMMARY ---\n")

print("Total documents loaded:", len(documents))
print("Total chunks created:", len(chunks))
print("Total vectors stored:", vector_store.index.ntotal)