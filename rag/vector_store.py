# rag/vector_store.py

import chromadb
from rag.document_builder import build_resume_document, build_jd_document
from rag.chunker import chunk_document
from rag.embedder import embed_chunks

# ---------------------------------------------------------------
# Set up a persistent ChromaDB client (saves to disk, not just memory)
# ---------------------------------------------------------------
def get_chroma_client():
    return chromadb.PersistentClient(path="./chroma_db")


def get_or_create_collection(client, name="career_assistant"):
    return client.get_or_create_collection(name=name)


# ---------------------------------------------------------------
# Store embedded chunks into ChromaDB
# ---------------------------------------------------------------
def store_chunks(collection, embedded_chunks):
    """
    Adds a list of embedded chunk dicts into the ChromaDB collection.
    Each chunk needs: text, embedding, and metadata.
    """
    if not embedded_chunks:
        print("Warning: no chunks to store — skipping.")
        return

    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for i, chunk in enumerate(embedded_chunks):
        # Unique ID per chunk: source_id + section + chunk_index
        chunk_id = f"{chunk['metadata']['source_id']}_{chunk['metadata']['section']}_{chunk['metadata']['chunk_index']}"
        ids.append(chunk_id)
        documents.append(chunk['text'])
        embeddings.append(chunk['embedding'])
        metadatas.append(chunk['metadata'])

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )
def replace_chunks(collection, source_id, embedded_chunks):
    """
    Deletes any existing chunks for this source_id, then stores the new ones.
    Use this instead of store_chunks() whenever a document might be re-uploaded
    under the same source_id (e.g. a user re-processing their resume).
    """
    existing = collection.get(where={"source_id": source_id})
    if existing["ids"]:
        collection.delete(ids=existing["ids"])

    store_chunks(collection, embedded_chunks)


# ---------------------------------------------------------------
# Test / usage example
# ---------------------------------------------------------------
if __name__ == '__main__':
    resume_text = """
    SARATH SASI

    Software Engineer

    Email: sarath@gmail.com

    EDUCATION

    Bachelor of Technology (B.Tech) in Computer Science
    CGPA: 8.74
    Graduated in 2023

    CERTIFICATIONS

    AWS Certified Cloud Practitioner
    Oracle Certified Java Associate

    EXPERIENCE

    Software Engineer
    Google
    June 2022 - August 2024

    Backend Developer
    Amazon
    September 2024 - Present

    SKILLS

    Python
    SQL
    Django
    AWS
    Docker
    Git
    REST API
    Linux
    Machine Learning
    Problem Solving

    PROJECTS

    Developed scalable REST APIs using Django.
    Worked with AWS EC2, RDS and S3.
    Implemented CI/CD pipelines using GitHub Actions.
    """

    jd_text = """
    Backend Python Developer

    Requirements

    Bachelor's Degree in Computer Science or related field.

    Minimum 3-5 years of experience.

    Required Skills

    Python
    SQL
    AWS
    Docker
    REST API
    Git

    Preferred

    Linux
    Django

    AWS Certification preferred.
    """

    resume_doc = build_resume_document(resume_text)
    jd_doc = build_jd_document(jd_text)

    resume_chunks = chunk_document(resume_doc, source_type='resume', source_id='sarath_resume')
    jd_chunks = chunk_document(jd_doc, source_type='jd', source_id='backend_jd')

    resume_chunks = embed_chunks(resume_chunks)
    jd_chunks = embed_chunks(jd_chunks)

    client = get_chroma_client()
    collection = get_or_create_collection(client)

    store_chunks(collection, resume_chunks)
    store_chunks(collection, jd_chunks)

    print(f"Stored {collection.count()} total chunks in ChromaDB")