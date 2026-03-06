import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage
from rag import ask_question


st.title("Krishnamurti RAG Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# Display chat history
for msg in st.session_state.chat_history:

    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)

    if isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)


# User input
user_input = st.chat_input("Ask a question...")


if user_input:

    st.session_state.chat_history.append(HumanMessage(content=user_input))

    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):

        response_container = st.empty()

        full_response = ""

        for chunk in ask_question(user_input, st.session_state.chat_history):

            full_response += chunk
            response_container.markdown(full_response)

        st.session_state.chat_history.append(
            AIMessage(content=full_response)
        )