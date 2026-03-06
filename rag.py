from langchain_community.vectorstores import FAISS
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

# embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en"
)

# load vector store
vector_store = FAISS.load_local(
    "vectorstore",
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = vector_store.as_retriever(search_kwargs={"k": 6})

# local LLM
llm = ChatOllama(
    model="llama3.1:8b",
    temperature=0,
)

prompt = ChatPromptTemplate.from_template(
"""
You are a Spiritual Teacher which guides answering the question from the user.

Only and only if its a spiritual question answer from the below context.
If the answer is not in the context, say "I don't know".
you can answer general questions.

Context:
{context}

Conversation:
{history}

Question:
{question}

Answer:
"""
)

chat_history=[]

def get_context(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def ask_question(question, chat_history):

    docs = retriever.invoke(question)

    context = get_context(docs)

    history_text = "\n".join(
        [
            f"User: {m.content}" if isinstance(m, HumanMessage)
            else f"Assistant: {m.content}"
            for m in chat_history
        ]
    )

    messages = prompt.format_messages(
        context=context,
        history=history_text,
        question=question
    )

    for chunk in llm.stream(messages):
        yield chunk.content


# if __name__ == "__main__":
#     x = input("Ask Question: \n")
#     ans = ask_question(x)

#     for a in ans :
#         print(a.content)

#     print(ans)