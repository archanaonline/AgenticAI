
import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000"
st.subheader("AI Customer Support Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input(
    "Ask a question about your documents"
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):

        with st.spinner("Searching knowledge base..."):

            try:

                response = requests.post(
                    f"{API_URL}/chat",
                    json={
                        "question": question,
                        "top_k": 3,
                        "min_similarity": 0.3
                    },
                    timeout=120
                )

                response.raise_for_status()

                result = response.json()

                answer = result["answer"]

                st.markdown(answer)

                with st.expander("Retrieved Sources"):

                    for source in result["sources"]:

                        st.write(
                            "Document:",
                            source["filename"]
                        )

                        st.write(
                            "Similarity:",
                            source["similarity_score"]
                        )

                        st.write(source["content"])

                        st.divider()

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer
                })

            except requests.RequestException as e:
                
                st.error( "Unable to connect to the RAG API.")
                st.write("Error Type:", type(e).__name__)
                st.write("Error Details:", str(e))
                st.exception(e)


from api_client import (
    check_backend,
    upload_document,
    get_documents
)

st.set_page_config(
    page_title="Agentic AI Customer Support",
    page_icon="🤖",
    layout="wide"
)

# Application Header
st.title("🤖 Agentic AI Customer Support")
st.caption("Intelligent Customer Support System")

# Sidebar
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "Dashboard",
        "Document Upload",
        "Knowledge Base",
        "AI Assistant"
    ]
)

# Backend Connection Status
st.sidebar.divider()

backend_status = check_backend()

if backend_status:
    st.sidebar.success("FastAPI Connected")
else:
    st.sidebar.error("FastAPI Disconnected")

if st.sidebar.button("Refresh Connection"):
    st.rerun()


# Dashboard
if page == "Dashboard":

    st.header("Dashboard")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Backend Status",
            "Online" if backend_status else "Offline"
        )

    with col2:
        if backend_status:
            try:
                result = get_documents()

                documents = (
                    result.get("documents", [])
                    if isinstance(result, dict)
                    else result
                )

                st.metric(
                    "Uploaded Documents",
                    len(documents)
                )

            except requests.RequestException:
                st.metric("Uploaded Documents", "Unavailable")
        else:
            st.metric("Uploaded Documents", "Unavailable")

    st.info(
        "Welcome to the Agentic AI Customer Support System."
    )


# Document Upload
elif page == "Document Upload":

    st.header("Upload Documents")

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "txt"]
    )

    if uploaded_file is not None:

        st.write("File Name:", uploaded_file.name)

        st.write(
            "File Size:",
            round(uploaded_file.size / 1024, 2),
            "KB"
        )

        if st.button(
            "Upload and Process",
            disabled=not backend_status
        ):

            try:
                with st.spinner(
                    "Uploading and processing document..."
                ):
                    result = upload_document(
                        uploaded_file
                    )

                st.success(
                    "Document upload request completed!"
                )

                st.json(result)

            except requests.RequestException as e:
                st.error(f"Upload failed: {e}")


# Knowledge Base
elif page == "Knowledge Base":

    st.header("Knowledge Base")

    if backend_status:

        try:
            result = get_documents()

            documents = (
                result.get("documents", [])
                if isinstance(result, dict)
                else result
            )

            if documents:
                st.dataframe(
                    documents,
                    use_container_width=True
                )
            else:
                st.info("No documents uploaded yet.")

        except requests.RequestException as e:
            st.error(f"Unable to retrieve documents: {e}")

    else:
        st.warning("Please start the FastAPI backend.")


# AI Assistant
elif page == "AI Assistant":

    st.header("AI Customer Support Assistant")

    st.info(
        "The RAG-based AI Assistant will be integrated "
        "in the next development phase."
    )

    st.chat_input(
        "Ask your question...",
        disabled=True
    )
