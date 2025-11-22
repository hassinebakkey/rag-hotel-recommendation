import os
from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
from langchain_community.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --------------------------
# Azure OpenAI environment variables
# --------------------------
os.environ["AZURE_OPENAI_ENDPOINT"] = ""
os.environ["AZURE_OPENAI_API_KEY"] = ""
os.environ["OPENAI_API_VERSION"] = ""

LLM_DEPLOYMENT = "gpt-4o"
EMBEDDINGS_DEPLOYMENT = "text-embedding-ada-002"

# --------------------------
# LangChain initialization
# --------------------------
# No need to explicitly pass azure_api_key anymore
llm = AzureChatOpenAI(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=LLM_DEPLOYMENT,
    api_version=os.environ["OPENAI_API_VERSION"]
)

embeddings = AzureOpenAIEmbeddings(
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    azure_deployment=EMBEDDINGS_DEPLOYMENT,
    api_version=os.environ["OPENAI_API_VERSION"]
)

vector_store = InMemoryVectorStore(embeddings)

# --------------------------
# Load and process CSV
# --------------------------
loader = CSVLoader(
    file_path='./app_hotel_reviews.csv',
    csv_args={'delimiter': ',', 'fieldnames': ['Hotel Name', 'User Review']}
)
docs = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200,
    chunk_overlap=20,
    add_start_index=True,
)
all_splits = text_splitter.split_documents(docs)
print(f"Split documents into {len(all_splits)} sub-documents.")

vector_store.add_documents(all_splits)

# --------------------------
# Simple RAG prompt
# --------------------------
prompt_template_text = """
You are an expert hotel review assistant. 
Based on the customer reviews provided, give a concise recommendation for where to stay in the city. 
Highlight the top hotels mentioned, their strengths, and any important drawbacks. 
If the context does not contain enough information, answer honestly that you cannot make a recommendation.

Context:
{context}

Conversation History:
{history}

User Question:
{question}

Answer:
"""

# --------------------------
# Interactive loop
# --------------------------
print("Enter 'exit' or 'quit' to close the program.")
history = []

while True:
    question = input("\nPlease enter your question: ")
    if question.lower() in ['exit', 'quit']:
        break

    retrieved_docs = vector_store.similarity_search(question, k=10)
    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    history_text = "\n\n".join(
        f"Q: {record['question']}\nA: {record['answer']}" for record in history
    ) if history else ""

    prompt_text = prompt_template_text.format(
        question=question,
        context=docs_content,
        history=history_text
    )

    answer = llm.invoke(prompt_text)
    print("\nAnswer:")
    print(answer.content)

    history.append({"question": question, "answer": answer.content})
