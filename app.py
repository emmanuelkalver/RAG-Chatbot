from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
loader=PyPDFLoader(r"C:\Users\kalve\Downloads\BEC503.pdf")
docs=loader.load()
text_splitter= RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
chunks= text_splitter.split_documents(docs)
embeddings= OllamaEmbeddings(model="nomic-embed-text")
print("Creating vector database.....")
vector_db= Chroma.from_documents(documents=chunks,embedding=embeddings,persist_directory="./chroma_db")
print(f"Success! saved {len(chunks)} chunks to ./chroma_db")