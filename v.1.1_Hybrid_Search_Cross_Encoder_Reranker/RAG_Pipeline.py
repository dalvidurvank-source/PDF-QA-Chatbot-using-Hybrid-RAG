from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.cross_encoders.huggingface import HuggingFaceCrossEncoder
from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker

load_dotenv()

class RAG_Pipeline:
  def __init__(self) -> None:
    self.uploaded_files=None
    self.docs=None
    self.splitted_docs=None
    self.model=ChatGoogleGenerativeAI(model="gemini-2.5-flash")
    self.embeddings=HuggingFaceEmbeddings(model='sentence-transformers/all-MiniLM-L6-v2')
    self.text_splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=50)
    self.vector_store=None
    self.faiss_retriever=None
    self.bm25_retriever=None
    self.ensemble_retriever=None

  def chunking_phase(self,uploaded_files:List):
    self.uploaded_files=uploaded_files
    self.docs = [Document(page_content=t, metadata={"source": f"doc_{i}"}) for i, t in enumerate(uploaded_files)]
    self.splitted_docs=self.text_splitter.split_documents(self.docs)
  
  def vector_embed(self):
    self.vector_store=FAISS.from_documents(self.splitted_docs,self.embeddings)
    

  def build_retrievers(self):
    self.faiss_retriever = self.vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    self.bm25_retriever = BM25Retriever.from_documents(self.splitted_docs)
    self.bm25_retriever.k = 2

    self.ensemble_retriever = EnsembleRetriever(
        retrievers=[self.bm25_retriever, self.faiss_retriever],
        weights=[0.4, 0.6]
    )
    
  def rerank_retrieve(self,prompt):
    self.cross_encoder_model=HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    self.compressor=CrossEncoderReranker(model=self.cross_encoder_model,top_n=5)
    self.compression_retriever=ContextualCompressionRetriever(base_compressor=self.compressor,
                                                            base_retriever=self.ensemble_retriever)
    docs=self.compression_retriever.invoke(prompt)
    return docs
  
  def generate(self,query,context):
    context="\n\n".join(d.page_content for d in context)
    system = (
        "Answer only using the provided context. "
        "If the answer is not in the context, say you don't know."
    )
    full_prompt = f"{system}\n\nContext:\n{context}\n\nQuestion: {query}"
    response = self.model.invoke(full_prompt)
    return response.content






