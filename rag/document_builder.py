# document_builder.py

import re

ALL_SECTION_HEADERS = [
    'NAME', 'CONTACT', 'CONTACT INFORMATION', 'PERSONAL INFORMATION', 'PROFILE',
    'SKILLS', 'TECHNICAL SKILLS', 'CORE SKILLS', 'KEY SKILLS', 'SKILL SET',
    'EXPERIENCE', 'WORK EXPERIENCE', 'PROFESSIONAL EXPERIENCE', 'EMPLOYMENT HISTORY',
    'WORK HISTORY', 'CAREER HISTORY',
    'EDUCATION', 'EDUCATIONAL BACKGROUND', 'ACADEMIC BACKGROUND',
    'ACADEMIC QUALIFICATIONS', 'QUALIFICATIONS',
    'CERTIFICATIONS', 'CERTIFICATES', 'LICENSES', 'LICENSES AND CERTIFICATIONS',
    'PROFESSIONAL CERTIFICATIONS',
    'PROJECTS', 'KEY PROJECTS', 'ACADEMIC PROJECTS', 'PERSONAL PROJECTS', 'PROJECT EXPERIENCE',
]

def extract_section(text, header_variants):
    boundary = '|'.join(re.escape(h) for h in ALL_SECTION_HEADERS)
    pattern = (
        r'(?:' + '|'.join(header_variants) + r')\s*\n'
        r'(.*?)'
        r'(?=\n\s*(?:' + boundary + r')\s*\n|\Z)'
    )
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    return match.group(1).strip() if match else ''

def build_resume_document(resume_text):
    return {
        'candidate_info': extract_section(resume_text, ['NAME', 'CONTACT']),
        'skills': extract_section(resume_text, ['SKILLS']),
        'experience': extract_section(resume_text, ['EXPERIENCE', 'WORK EXPERIENCE']),
        'education': extract_section(resume_text, ['EDUCATION']),
        'certifications': extract_section(resume_text, ['CERTIFICATIONS','CERTIFICATES']),
        'projects': extract_section(resume_text, ['PROJECTS','ACADEMIC PROJECTS']),
    }


def build_jd_document(jd_text):
    return {
        'position': extract_section(jd_text, ['POSITION', 'JOB TITLE']),
        'requirements': extract_section(jd_text, ['REQUIREMENTS']),
        'responsibilities': extract_section(jd_text, ['RESPONSIBILITIES']),
        'required_skills': extract_section(jd_text, ['REQUIRED SKILLS', 'SKILLS']),
        'preferred': extract_section(jd_text, ['PREFERRED']),
    }