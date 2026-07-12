import streamlit as st
import pdfplumber
from RAG_Pipeline import RAG_Pipeline
st.set_page_config("QNA Chatbot")
st.header("QNA Chatbot")

if "all_docs" not in st.session_state:
    st.session_state.all_docs = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


uploaded_files=st.file_uploader("Upload pdf file to question",type="pdf",accept_multiple_files=True)

if st.button("Process PDFs"):
    with st.spinner("Processing files..."):
      docs=[]
      for uploaded_file in uploaded_files:
        with pdfplumber.open(uploaded_file) as pdf:
            all_text = ""
            
            # Iterate through each page of the current PDF
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text()
                if text:
                    all_text += f"\n--- Page {page_num} ---\n{text}"
            st.session_state.all_docs.append(all_text)

        st.success(f"✅{uploaded_file.name} processed successfully!")

chat_history=[]

@st.cache_resource
def setup_rag(docs):
    rag = RAG_Pipeline()
    rag.chunking_phase(list(docs))
    rag.vector_embed()
    rag.build_retrievers()
    return rag



if st.session_state.all_docs:
    rag=setup_rag(tuple(st.session_state.all_docs))
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.write(message["content"])
    prompt=st.chat_input("Ask QNA about the uploaded PDFs")
    
    if prompt:                        
            st.session_state.chat_history.append({"role":"user","content":prompt})
            with st.chat_message("user"):
                st.write(prompt)
            
            with st.spinner("Searching.."):
                context=rag.rerank_retrieve(prompt)
                answer=rag.generate(prompt,context)
            
            with st.chat_message("assistant"):
                st.write(answer)
                st.session_state.chat_history.append({"role":"assistant","content":answer})

for msg in chat_history:
    if (msg["role"]=="user"):
        with st.chat_message("user"):
            st.write(msg["content"])
    elif(msg["role"]=="ai"):
        with st.chat_message("ai"):
            st.write(msg["content"])
        





