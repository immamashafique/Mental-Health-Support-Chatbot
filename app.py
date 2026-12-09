import streamlit as st
from pathlib import Path

from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_classic.chains import LLMChain
from langchain_classic.memory import ConversationBufferMemory


# Streamlit page configuration
st.set_page_config(
    page_title="Mental Health Support Chatbot",
    page_icon="💙",
    layout="centered"
)

st.title("💙 Mental Health Support Chatbot")

st.caption(
    "An AI-powered chatbot using RAG, LangChain, Hugging Face and FAISS."
)

st.info(
    "This chatbot provides educational support only. "
    "It does not replace professional mental health care."
)


# Project paths
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "mental_health.pdf"


# Initialize AI components
@st.cache_resource
def initialize_chatbot():

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"PDF file not found: {PDF_PATH}. "
            "Please place mental_health.pdf inside the data folder."
        )

    # Load Hugging Face language model
    hf_pipeline = pipeline(
        "text-generation",
        model="thrishala/mental_health_chatbot",
        max_new_tokens=200,
        do_sample=True,
        temperature=0.7
    )

    llm = HuggingFacePipeline(pipeline=hf_pipeline)

    # Load PDF document
    pdf_loader = PyPDFLoader(str(PDF_PATH))
    documents = pdf_loader.load()

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    # Generate embeddings
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/msmarco-distilbert-base-v4"
    )

    # Create FAISS vector store
    vector_store = FAISS.from_documents(
        chunks,
        embedding
    )

    # Conversation memory
    memory = ConversationBufferMemory(
        memory_key="history",
        input_key="input"
    )

    # Prompt template
    prompt = PromptTemplate(
        input_variables=["history", "context", "input"],
        template="""
You are a helpful mental health support chatbot.

Provide supportive, empathetic and educational information.
Do not diagnose mental health conditions.
Do not replace professional medical advice.

Previous Conversation:
{history}

Relevant Documents:
{context}

User Question:
{input}

Answer:
"""
    )

    # Create conversational chain
    chain = LLMChain(
        llm=llm,
        prompt=prompt,
        memory=memory,
        verbose=False
    )

    return vector_store, chain


# Retrieve relevant documents
def retrieve_from_faiss(vector_store, query):

    results = vector_store.similarity_search(
        query,
        k=3
    )

    return results


# Generate chatbot response using RAG
def generate_response(vector_store, chain, query):

    retrieved_documents = retrieve_from_faiss(
        vector_store,
        query
    )

    context = "\n\n".join(
        [doc.page_content for doc in retrieved_documents]
    )

    response = chain.invoke(
        {
            "context": context,
            "input": query
        }
    )

    return response["text"]


# Initialize chatbot
try:
    with st.spinner("Loading chatbot and knowledge base..."):
        vector_store, chain = initialize_chatbot()

    st.success("Chatbot is ready!")

except Exception as error:
    st.error(f"Unable to initialize chatbot: {error}")
    st.stop()


# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# Chat input
user_input = st.chat_input(
    "Ask me anything about mental health..."
)


# Generate response
if user_input:

    # Display user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # Generate assistant response
    with st.chat_message("assistant"):

        with st.spinner("Generating response..."):

            try:
                response = generate_response(
                    vector_store,
                    chain,
                    user_input
                )

                st.markdown(response)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response
                    }
                )

            except Exception as error:
                st.error(f"Something went wrong: {error}")


# Clear conversation
if st.sidebar.button("Clear Conversation"):

    st.session_state.messages = []
    st.rerun()


st.sidebar.title("About")

st.sidebar.write(
    """
    This application uses Retrieval-Augmented Generation (RAG)
    to retrieve relevant information from PDF documents and
    generate responses using a Hugging Face language model.
    """
)

st.sidebar.caption(
    "For educational purposes only."
)
a
