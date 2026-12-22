
import streamlit as st

st.set_page_config(
    page_title="Agentic AI - File Upload",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Agentic AI Application")
st.subheader("Upload Documents")

uploaded_file = st.file_uploader(
    "Choose a file",
    type=["pdf", "txt", "csv", "docx", "xlsx"]
)

if uploaded_file is not None:

    st.success("File uploaded successfully!")

    st.write("File Name:", uploaded_file.name)
    st.write("File Type:", uploaded_file.type)
    st.write("File Size:", uploaded_file.size, "bytes")

    if uploaded_file.type == "text/plain":
        content = uploaded_file.getvalue().decode("utf-8")

        st.subheader("File Content")
        st.text_area(
            "Preview",
            content,
            height=300
        )

    if st.button("Process with AI Agent"):
        st.info("AI Agent processing started...")
