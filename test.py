import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchRun,
)
from langchain.agents import create_agent
from langchain_community.callbacks import StreamlitCallbackHandler

# ---------------------------------------------------
# Tools
# ---------------------------------------------------

arxiv_wrapper = ArxivAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=200
)
arxiv = ArxivQueryRun(api_wrapper=arxiv_wrapper)

wiki_wrapper = WikipediaAPIWrapper(
    top_k_results=1,
    doc_content_chars_max=200
)
wiki = WikipediaQueryRun(api_wrapper=wiki_wrapper)

search = DuckDuckGoSearchRun(name="Search")

tools = [search, arxiv, wiki]

# ---------------------------------------------------
# Streamlit UI
# ---------------------------------------------------

st.title("🔎 LangChain - Chat with search")

st.markdown(
    """
    This chatbot uses Groq with LangChain tools.
    It can search DuckDuckGo, Wikipedia, and arXiv.
    """
)

# ---------------------------------------------------
# Sidebar
# ---------------------------------------------------

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter your Groq API Key:",
    type="password"
)

model_name = st.sidebar.selectbox(
    "Select Groq Model",
    [
        "llama-3.3-70b-versatile",
        "llama-3.1-8b-instant",
    ]
)

# ---------------------------------------------------
# Chat History
# ---------------------------------------------------

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Hi, I'm a chatbot who can search the web. How can I help you?"
        }
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# ---------------------------------------------------
# User Input
# ---------------------------------------------------

if prompt := st.chat_input(placeholder="What is machine learning?"):

    if not api_key:
        st.warning("Please enter your Groq API key in the sidebar.")
        st.stop()

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    # Display user message
    st.chat_message("user").write(prompt)

    # ---------------------------------------------------
    # LLM
    # ---------------------------------------------------

    llm = ChatGroq(
        groq_api_key=api_key,
        model_name=model_name,
        temperature=0,
        streaming=False
    )

    # ---------------------------------------------------
    # Agent
    # ---------------------------------------------------

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful search assistant.\n"
            "You have access to three tools:\n"
            "1. Search: use this for current web or general internet search.\n"
            "2. wikipedia: use this for encyclopedia-style factual questions.\n"
            "3. arxiv: use this for research papers and academic topics.\n\n"
            "Use tools only when needed. "
            "When calling a tool, provide a simple short search query as the tool input. "
            "Do not pass long paragraphs, JSON objects, markdown, or multiple questions into a tool. "
            "After receiving tool results, explain the answer clearly to the user."
        )
    )

    # ---------------------------------------------------
    # Assistant Response
    # ---------------------------------------------------

    with st.chat_message("assistant"):

        st_cb = StreamlitCallbackHandler(
            st.container(),
            expand_new_thoughts=False
        )

        try:
            response = agent.invoke(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ]
                },
                config={
                    "callbacks": [st_cb]
                }
            )

            answer = response["messages"][-1].content

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

            st.write(answer)

        except Exception as e:
            error_message = str(e)

            st.error("The agent failed while calling a tool.")
            st.write(error_message)

            st.info(
                "Try a simpler question first, for example: "
                "`What is machine learning?` or `Search latest AI news`."
            )