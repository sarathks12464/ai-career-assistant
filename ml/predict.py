import joblib
import pandas as pd
from ml.experience_extractor import get_experience_feature  # from earlier
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from ml.experience_extractor import count_companies

# ---------------------------------------------------------------
# 1. Load saved model + skill vocabulary (built once during training)
# ---------------------------------------------------------------
model = joblib.load('D:\Desktop\python_project\models\model.pkl')

with open('D:\Desktop\python_project\models\skills.json') as f:
    KNOWN_SKILLS = json.load(f)

# ---------------------------------------------------------------
# 2. Extract skills from raw resume/JD text
# ---------------------------------------------------------------
def extract_skills_from_text(text):
    text = text.lower()

    found = []

    for skill in KNOWN_SKILLS:
        pattern = r'\b' + re.escape(skill.lower()) + r'\b'

        if re.search(pattern, text):
            found.append(skill)

    return found


# ---------------------------------------------------------------
# New extractors for GPA and graduation year
# ---------------------------------------------------------------
def extract_gpa(text):
    match = re.search(r'(?:gpa|cgpa)[:\s]*(\d+\.?\d*)', text, re.IGNORECASE)
    return float(match.group(1)) if match else None

def extract_graduation_year(text):
    match = re.search(r'(?:graduat\w*|passed?|completed)[^\d]{0,20}(\d{4})', text, re.IGNORECASE)
    return int(match.group(1)) if match else None

# ---------------------------------------------------------------
# expereince extractor from jd
# ---------------------------------------------------------------
NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10
}

def extract_min_experience(jd_text):
    """
    Extracts the minimum years of experience required from a job description.
    Supports:
        3 years
        3+ years
        3-5 years
        3 to 5 years
        minimum 5 years
        at least 4 years
        five years
    """

    text = jd_text.lower()

    patterns = [

        # 3-5 years
        r'(\d+)\s*-\s*\d+\s*years?',

        # 3 to 5 years
        r'(\d+)\s*to\s*\d+\s*years?',

        # minimum 5 years
        r'minimum\s*(\d+)\+?\s*years?',

        # at least 4 years
        r'at\s+least\s*(\d+)\+?\s*years?',

        # 3+ years
        r'(\d+)\+?\s*years?'
    ]

    # Try numeric patterns first
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))

    # Try word numbers (five years, six years...)
    for word, number in NUMBER_WORDS.items():
        if re.search(rf'\b{word}\s+years?\b', text):
            return number

    return 0
import re

# Higher value = Higher qualification
DEGREE_HIERARCHY = {
    "diploma": 1,
    "associate": 2,
    "bachelor": 3,
    "master": 4,
    "phd": 5
}


def extract_degree_level(text):
    """
    Returns the highest degree level found in the text.

    Supports:
    Diploma
    Associate
    Bachelor's
    Master's
    PhD
    """

    text = text.lower()

    patterns = {
        "phd": [
            r"\bph\.?d\b",
            r"\bdoctorate\b",
            r"\bdoctoral\b"
        ],

        "master": [
            r"\bmaster'?s\b",
            r"\bm\.?tech\b",
            r"\bm\.?e\b",
            r"\bm\.?sc\b",
            r"\bmba\b",
            r"\bms\b"
        ],

        "bachelor": [
            r"\bbachelor'?s\b",
            r"\bb\.?tech\b",
            r"\bb\.?e\b",
            r"\bb\.?sc\b",
            r"\bbca\b",
            r"\bbcom\b",
            r"\bba\b"
        ],

        "associate": [
            r"\bassociate\b"
        ],

        "diploma": [
            r"\bdiploma\b"
        ]
    }

    highest_level = 0

    for degree, regex_list in patterns.items():

        for pattern in regex_list:

            if re.search(pattern, text):

                highest_level = max(highest_level, DEGREE_HIERARCHY[degree])

    return highest_level
def check_degree_match(resume_text, jd_text):
    """
    Returns:
        1 -> Candidate satisfies JD degree
        0 -> Candidate does not satisfy JD degree
    """

    candidate_degree = extract_degree_level(resume_text)
    required_degree = extract_degree_level(jd_text)

    # No degree mentioned in JD
    if required_degree == 0:
        return 1

    return int(candidate_degree >= required_degree)
def compute_skill_cosine_sim(resume_skills, jd_skills):
    if not jd_skills:
        return 0.0

    vocabulary = jd_skills

    def to_vector(skill_list):
        skill_set = set(s.lower() for s in skill_list)
        return [1 if skill.lower() in skill_set else 0 for skill in vocabulary]

    resume_vec = to_vector(resume_skills)
    jd_vec = to_vector(jd_skills)

    return cosine_similarity([resume_vec], [jd_vec])[0][0]


# ---------------------------------------------------------------
# Updated compute_features()
# ---------------------------------------------------------------
def compute_features(resume_text, jd_text):
    resume_skills = extract_skills_from_text(resume_text)
    jd_skills = extract_skills_from_text(jd_text)

    # --- Skills ---
    num_skills = len(resume_skills)
    resume_set, jd_set = set(resume_skills), set(jd_skills)
    skill_overlap_pct = len(resume_set & jd_set) / len(jd_set) if jd_set else 0.0

    skill_cosine_sim = compute_skill_cosine_sim(resume_skills, jd_skills)


    # --- Experience ---
    num_companies_guess = count_companies(resume_text)
    experience_years_final = get_experience_feature(resume_text)

    min_experience_years = extract_min_experience(jd_text)
    meets_experience_requirement = int(experience_years_final >= min_experience_years)
    # --- Education: degree level match ---
    degree_match = check_degree_match(resume_text, jd_text)
    # --- Education: GPA (NEW) ---
    gpa = extract_gpa(resume_text)
    educational_result_numeric = gpa if gpa is not None else 0
    has_valid_result = int(gpa is not None)

    # --- Education: graduation year (NEW) ---
    grad_year = extract_graduation_year(resume_text)
    has_graduation_year = int(grad_year is not None)
    years_since_graduation = (2026 - grad_year) if grad_year is not None else 0

    # --- Certification ---
    has_certification = int('certifi' in resume_text.lower())

    return {
        'num_previous_companies': num_companies_guess,
        'has_certification': has_certification,
        'has_valid_result': has_valid_result,
        'num_skills': num_skills,
        'skill_overlap_pct': skill_overlap_pct,
        'skill_cosine_sim': skill_cosine_sim,
        'degree_match': degree_match,
        'total_experience_years': experience_years_final,
        'experience_years_final': experience_years_final,
        'meets_experience_requirement': meets_experience_requirement,
        'min_experience_years': min_experience_years,
        'educational_result_numeric': educational_result_numeric,
        'years_since_graduation': years_since_graduation,
        'has_graduation_year': has_graduation_year,
    }   

def predict_match_score(resume_text, jd_text):
    features = compute_features(resume_text, jd_text)
    feature_df = pd.DataFrame([features])
    feature_df = feature_df[model.feature_names_in_]  # enforce correct column order
    score = model.predict(feature_df)[0]
    #return calibrate_score(score)
    return round(score * 100, 1)  # as a percentage

# ---------------------------------------------------------------
# Example usage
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
    score = predict_match_score(resume_text, jd_text)
    print(f"Match Score: {score}%")
    # print(extract_skills_from_text(jd_text))
    # print(extract_skills_from_text(resume_text))    
    # pfeatures = compute_features(resume_text, jd_text)
    features = compute_features(resume_text, jd_text)
    print("\nExtracted Features:")
    for key, value in features.items():
        print(f"{key}: {value}")

    feature_df = pd.DataFrame([features])
    feature_df = feature_df[model.feature_names_in_]

    score = model.predict(feature_df)[0]