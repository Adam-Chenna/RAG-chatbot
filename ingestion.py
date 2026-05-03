from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import os

def process_pdf(uploaded_file):
    temp_path = "temp.pdf"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader(temp_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100  # overlap
    )

    chunks = splitter.split_documents(docs)

    os.remove(temp_path)

    return chunks