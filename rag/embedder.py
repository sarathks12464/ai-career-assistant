# rag/embedder.py

from sentence_transformers import SentenceTransformer

_model = None

def get_embedding_model():
    """
    Loads the embedding model once and reuses it — loading it fresh
    every call would be slow, since it involves reading model weights
    from disk each time.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer('all-MiniLM-L6-v2')
    return _model


def embed_chunks(chunks):
    """
    Takes a list of chunk dicts (from chunker.py) and adds an 'embedding'
    key to each one, containing its vector representation.
    """
    model = get_embedding_model()
    texts = [chunk['text'] for chunk in chunks]
    embeddings = model.encode(texts)

    for chunk, embedding in zip(chunks, embeddings):
        chunk['embedding'] = embedding.tolist()  # convert numpy array to plain list

    return chunks


if __name__ == '__main__':
    from rag.document_builder import build_resume_document
    from rag.chunker import chunk_document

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
    resume_doc = build_resume_document(resume_text)
    resume_chunks = chunk_document(resume_doc, source_type='resume', source_id='sarath_resume')

    embedded_chunks = embed_chunks(resume_chunks)

    for c in embedded_chunks:
        print(f"Section: {c['metadata']['section']}")
        print(f"Text: {c['text'][:50]}...")
        print(f"Embedding length: {len(c['embedding'])}")
        print(f"First 5 values: {c['embedding'][:5]}")
        print()