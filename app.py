# app.py

import streamlit as st
from ml.predict import predict_match_score
from rag.document_builder import build_resume_document, build_jd_document
from rag.chunker import chunk_document
from rag.embedder import embed_chunks
from rag.vector_store import get_chroma_client, get_or_create_collection, store_chunks
from rag.generator import answer_question
from rag.retriever import retrieve_chunks
from rag.vector_store import replace_chunks

st.set_page_config(page_title="AI Career Assistant", layout="centered")
st.title("AI Career Assistant")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "resume_id" not in st.session_state:
    st.session_state.resume_id = None
if "jd_id" not in st.session_state:
    st.session_state.jd_id = None
if "match_score" not in st.session_state:
    st.session_state.match_score = None

st.header("1. Upload your resume and job description")

resume_text = st.text_area("Paste your resume text", height=200)
jd_text = st.text_area("Paste the job description text", height=200)

if st.button("Process documents"):
    if not resume_text.strip() or not jd_text.strip():
        st.warning("Please paste both resume and JD text first.")
    else:
        with st.spinner("Processing..."):
            st.session_state.match_score = predict_match_score(resume_text, jd_text)

            resume_id = "session_resume"
            jd_id = "session_jd"

            resume_doc = build_resume_document(resume_text)
            jd_doc = build_jd_document(jd_text)

            resume_chunks = embed_chunks(chunk_document(resume_doc, "resume", resume_id))
            jd_chunks = embed_chunks(chunk_document(jd_doc, "jd", jd_id))

            client = get_chroma_client()
            collection = get_or_create_collection(client)
            replace_chunks(collection, resume_id, resume_chunks)
            replace_chunks(collection, jd_id, jd_chunks)

            st.session_state.resume_id = resume_id
            st.session_state.jd_id = jd_id
            st.session_state.messages = []

        st.success("Documents processed!")

if st.session_state.match_score is not None:
    st.header("2. Match Score")
    st.metric("Predicted Match", f"{st.session_state.match_score}%")

if st.session_state.resume_id:
    st.header("3. Ask about your match")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("e.g. What skills am I missing?")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                r_chunks = retrieve_chunks(question, source_id=st.session_state.resume_id)
                jd_chunks = retrieve_chunks(question, source_id=st.session_state.jd_id)
                result = answer_question(question, chunks=r_chunks + jd_chunks)
                # r_chunks = retrieve_all_sections(st.session_state.resume_id)
                # jd_chunks = retrieve_all_sections(st.session_state.jd_id)
                # result = answer_question(question, chunks=r_chunks + jd_chunks)

                st.write(result["answer"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": result["answer"]}
                )