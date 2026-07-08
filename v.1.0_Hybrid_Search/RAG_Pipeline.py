import os
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
load_dotenv()

class RAG_Pipeline:
  def __init__(self) -> None:
    self.model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    self.embeddings=HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')
    self.text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    self.vector_store=None

  def chunking_phase(self,uploaded_files:List):
    docs = [Document(page_content=t, metadata={"source": f"doc_{i}"}) for i, t in enumerate(uploaded_files)]
    splitted=self.text_splitter.split_documents(docs)
    return splitted,uploaded_files
  
  def vector_embed(self,splitted):
    self.vector_store=FAISS.from_documents(splitted,self.embeddings)
    

  def retriever(self,prompt,splitted):
    r=self.vector_store.as_retriever(search_kwargs={"k":3})
    bm25_retriever=BM25Retriever.from_texts(splitted,kwargs={"k":2})
    ensemble=EnsembleRetriever(
      retrievers=[bm25_retriever,r],
      weights=[0.4,0.6]
    )
    relevant_docs=ensemble.invoke(prompt)
    return relevant_docs
  
  def generate(self,query,docs):
    context="\n\n".join(d.page_content for d in docs)
    system = (
        "Answer only using the provided context. "
        "If the answer is not in the context, say you don't know."
    )
    full_prompt = f"{system}\n\nContext:\n{context}\n\nQuestion: {query}"
    response = self.model.invoke(full_prompt)
    return response.content




