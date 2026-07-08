"""
experience_extractor.py

Extracts years of experience from raw resume text using a 3-tier fallback:
1. Sum of actual job start/end date ranges (most accurate)
2. Explicitly stated experience claims ("4 years experience")
3. Company-count proxy (least accurate, last resort)
"""

import re
from datetime import datetime

"""
company_extractor.py

Extracts company/organization names from resume text
using spaCy Named Entity Recognition.
"""

def extract_experience_section(resume_text):
    match = re.search(
        r'EXPERIENCE\s*\n(.*?)(?=\n[A-Z\s]{4,}\n|\Z)',
        resume_text, re.DOTALL
    )
    return match.group(1) if match else ''

def extract_company_names(resume_text):
    section = extract_experience_section(resume_text)
    lines = [l.strip() for l in section.split('\n') if l.strip()]
    companies = []
    date_pattern = re.compile(r'\d{4}|present|current', re.IGNORECASE)
    for i, line in enumerate(lines):
        if i + 1 < len(lines) and date_pattern.search(lines[i + 1]):
            companies.append(line)
    return list(dict.fromkeys(companies))

def count_companies(resume_text):
    return len(extract_company_names(resume_text))

# -----------------------------------------------------
# Example
# -----------------------------------------------------

if __name__ == "__main__":

    resume = """
    Worked at Google as Software Engineer.

    Later joined Amazon as Backend Developer.

    Currently working at Microsoft as Senior Engineer.
    """

    companies = extract_company_names(resume)

    print("Companies:", companies)

    print("Count:", len(companies))

# ---------------------------------------------------------------
# Tier 1: Extract and sum real date ranges from job history
# ---------------------------------------------------------------
def extract_date_ranges(resume_text):
    """
    Finds patterns like:
    'Nov 2019 - Present', 'January 2016 to January 2019', '2018-2021'
    Returns a list of (start_str, end_str) tuples.
    """
    pattern = (
        r'([A-Za-z]{3,9}\.?\s+\d{4}|\d{4})\s*(?:-|–|to)\s*'
        r'([A-Za-z]{3,9}\.?\s+\d{4}|\d{4}|Present|Current|Till Date)'
    )
    return re.findall(pattern, resume_text, re.IGNORECASE)


def parse_date(date_str):
    """Parses a single date string into a datetime object."""
    date_str = str(date_str).strip()
    if date_str.lower() in ('present', 'current', 'till date'):
        return datetime.now()
    for fmt in ('%B %Y', '%b %Y', '%b. %Y', '%Y'):
        try:
            return datetime.strptime(date_str, fmt)
        except ValueError:
            continue
    return None


def total_experience_years(date_pairs):
    """Sums the duration of all (start, end) date pairs into total years."""
    total_months = 0
    for start_str, end_str in date_pairs:
        d1, d2 = parse_date(start_str), parse_date(end_str)
        if d1 and d2 and d2 >= d1:
            total_months += (d2.year - d1.year) * 12 + (d2.month - d1.month)
    return round(total_months / 12, 1)


# ---------------------------------------------------------------
# Tier 2: Extract explicitly stated experience claims
# ---------------------------------------------------------------
def extract_stated_experience(resume_text):
    """
    Catches phrases like:
    '4 years of experience', '5+ years experience', 'experience of 3 years'
    Returns an int or None if no match found.
    """
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
        r'experience\s*(?:of|:)?\s*(\d+)\+?\s*years?',
    ]
    for pattern in patterns:
        match = re.search(pattern, resume_text, re.IGNORECASE)
        if match:
            return int(match.group(1))
    return None


# ---------------------------------------------------------------
# Tier 3 + combined fallback logic
# ---------------------------------------------------------------
def get_experience_feature(resume_text, num_companies_found=0):
    """
    Returns years of experience using a 3-tier fallback:
    1. Sum of real date ranges (most accurate, if dates exist)
    2. Explicitly stated experience ("4 years experience")
    3. Company-count proxy (least accurate, last resort)
    """
    # 1. Best: sum actual date ranges
    date_pairs = extract_date_ranges(resume_text)
    years_from_dates = total_experience_years(date_pairs)
    if years_from_dates > 0:
        return years_from_dates

    # 2. Next best: explicitly stated experience
    stated_years = extract_stated_experience(resume_text)
    if stated_years is not None:
        return stated_years

    # 3. Last resort: company-count proxy
    return count_companies(resume_text)


# ---------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------
if __name__ == '__main__':
    test_cases = [
        "Software Engineer, Coca-Cola — Nov 2019 to Present. Data Analyst, XYZ Corp — June 2016 - Jan 2019.",
        "Software developer with 4 years experience in Python and Django.",
        "Worked at Google, Amazon, Microsoft,TCS as a backend developer.",  # no dates, no stated years
    ]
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

    for i, text in enumerate(test_cases, 1):
        result = get_experience_feature(resume_text)
        print(f"Test {i}: {result} years")
        print(f"  Text: {text}")
        print()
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
    print(extract_company_names(resume_text))
