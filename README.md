
# Mental Health Support Chatbot 💙

An AI-powered Mental Health Support Chatbot built using Python, Streamlit, LangChain, Hugging Face, FAISS, and Retrieval-Augmented Generation (RAG).

## Project Overview

This project is designed to provide educational mental health support through an interactive AI chatbot.

It uses Retrieval-Augmented Generation (RAG) to retrieve relevant information from PDF documents and generate context-aware responses using a Hugging Face language model.

The application combines semantic search, vector embeddings, and conversational memory to improve the relevance of chatbot responses.

## Features

- AI-powered conversational chatbot
- Retrieval-Augmented Generation (RAG)
- PDF document loading and processing
- Text chunking and preprocessing
- Semantic embeddings using Hugging Face
- Vector similarity search using FAISS
- Retrieval of top 3 relevant document chunks
- Conversation memory
- Interactive Streamlit interface

## Tech Stack

- Python
- Streamlit
- LangChain
- Hugging Face Transformers
- Hugging Face Embeddings
- FAISS
- Sentence Transformers
- PyPDF

## Models Used

### Language Model
thrishala/mental_health_chatbot

### Embedding Model
sentence-transformers/msmarco-distilbert-base-v4

## RAG Architecture

The application follows these steps:

1. Load the PDF knowledge base using PyPDFLoader.
2. Split the document into smaller chunks using RecursiveCharacterTextSplitter.
3. Generate vector embeddings using Hugging Face.
4. Store embeddings in the FAISS vector store.
5. Perform similarity search when a user submits a query.
6. Retrieve the top 3 relevant document chunks.
7. Pass retrieved context and conversation history to the language model.
8. Generate a response based on the retrieved information.

## Project Structure

Mental-Health-Support-Chatbot/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    └── mental_health.pdf

## Installation

### 1. Clone the repository

git clone https://github.com/YOUR_USERNAME/Mental-Health-Support-Chatbot.git

### 2. Navigate to the project folder

cd Mental-Health-Support-Chatbot

### 3. Create a virtual environment

python -m venv venv

### 4. Activate the environment

Windows:

venv\Scripts\activate

### 5. Install dependencies

pip install -r requirements.txt

### 6. Add the PDF document

Place your mental_health.pdf file inside the data folder.

### 7. Run the application

streamlit run app.py

## Application

The chatbot provides an interactive interface where users can ask mental health-related questions and receive AI-generated educational responses.

## Disclaimer

This application is intended for educational and informational purposes only. It does not provide medical diagnoses, treatment, or professional mental health advice. It is not a substitute for consulting qualified healthcare professionals.
