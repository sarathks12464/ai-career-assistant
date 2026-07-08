from langchain_text_splitters import RecursiveCharacterTextSplitter
from rag.document_builder import build_resume_document, build_jd_document

def get_text_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )


def chunk_document(document_dict, source_type, source_id):
    """
    Takes a structured document (from document_builder.py) and splits
    each section into chunks, tagging each chunk with metadata so you
    know exactly where it came from.

    document_dict: e.g. {'skills': '...', 'experience': '...', ...}
    source_type: 'resume' or 'jd'
    source_id: a unique identifier (e.g. filename or user session id)
    """
    splitter = get_text_splitter()
    chunks = []

    for section_name, section_text in document_dict.items():
        if not section_text.strip():
            continue  # skip empty sections

        section_chunks = splitter.split_text(section_text)

        for i, chunk_text in enumerate(section_chunks):
            chunks.append({
                'text': chunk_text,
                'metadata': {
                    'source_type': source_type,   # 'resume' or 'jd'
                    'source_id': source_id,
                    'section': section_name,       # 'skills', 'experience', etc.
                    'chunk_index': i,
                }
            })

    return chunks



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

    print(f"Resume produced {len(resume_chunks)} chunks")
    print(f"JD produced {len(jd_chunks)} chunks")
    for c in resume_chunks:
        print(c)