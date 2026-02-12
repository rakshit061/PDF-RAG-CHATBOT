import streamlit as st
from langchain_chroma import Chroma 
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory 
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate , MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
import tempfile
import os
from dotenv import load_dotenv
load_dotenv()

#os.environ["HF_TOKEN"]=os.getenv("HF_TOKEN")
embeddings=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Setting up steramlit 
st.title("Conversational RAG with PDF uploads and Chat history")
st.write("Upload pdf and chat with their content")

api_key=st.text_input("Enter youd GROQ api key",type="password")

# check f api key is provided 
if api_key:
    llm=ChatGroq(groq_api_key=api_key,model_name="meta-llama/llama-4-scout-17b-16e-instruct")



    # chat interface
    session_id=st.text_input("session ID",value="default_session")

    #statefull chat history
    if 'store' not in st.session_state:
        st.session_state.store={}
    uploaded_files=st.file_uploader("choose a PDF file",type="pdf",accept_multiple_files=True)   



    if uploaded_files:
        document = []

        for uploaded_file in uploaded_files:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                temp_path = tmp.name

        loader = PyPDFLoader(temp_path)
        docs = loader.load()
        document.extend(docs)



#spliit and create embeddings for the documents    
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000,chunk_overlap=200)
        splits=text_splitter.split_documents(document)
        vectorstore=Chroma.from_documents(documents=splits,embedding=embeddings)
        retriever=vectorstore.as_retriever()

# contextualize_q_system_prompt=(
#     "Given a chat history and ther latest user question"
#     "which might refernece context in the chat history,"
#     "formulate a standaloen question which can be understood"
#     "without the chat history. Do not answer the question"
#     "just reformulate it if needed and otherwise return it as it is"
# )    
# contextualize_q_prompt=ChatPromptTemplate.from_messages(
#     [
#         ("system",contextualize_q_system),
#         MessagesPlaceholder("chat_history"),
#         ("human","{input}"),
#     ]
# )
# history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_prompt)

system_prompt=(
    "you are an assistant for question-answer prompt"
    "use the following pieces of the retrieved context to answer"
    "the question . if you dont know the answer,say that you"
    "dont know. Use three sentences maximum and keep the "
    "answer concise"
    "\n\n"
    "{context}"
)
# question_answer_chain=create_stuff_documents_chain(llm,qa_prompt)
# rag_chain=create_retrieval_chain(history_aware_retriever,question_answer_chain)
if api_key and uploaded_files:
    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}")
    ])
    def retrieve_docs(inputs):
        docs = retriever.invoke(inputs["input"])
        context = "\n\n".join(doc.page_content for doc in docs)
        return {
        "context": context,
        "input": inputs["input"],
        "chat_history": inputs["chat_history"],
    }
    retrieval_runnable = RunnableLambda(retrieve_docs)

    rag_pipeline = (
    RunnablePassthrough()
    | retrieval_runnable
    | qa_prompt
    | llm
)

    def get_session_history(session:str)->BaseChatMessageHistory:
        if session_id not in st.session_state.store:
            st.session_state.store[session_id]=ChatMessageHistory()
        return st.session_state.store[session_id]   
    conversational_rag_chain=RunnableWithMessageHistory(
        rag_pipeline,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
)

    user_input=st.text_input("Your Question")
    if user_input:
# session_history=get_session_history=get_session_history(session_id)
        response=conversational_rag_chain.invoke(
            {"input":user_input},
            config={
            "configurable":{"session_id":session_id}
        }
    )
        st.write(st.session_state.store)
        st.success(response.content)
        st.write("Chat history")
        for msg in get_session_history(session_id).messages:
            st.write(f"{msg.type}:{msg.content}")
else:
    st.warning("PLease enter your key")    