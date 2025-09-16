import streamlit as st
import spacy
import tempfile
from pdfminer.high_level import extract_text as extract_pdf_text
import docx2txt
import os
from sentence_transformers import SentenceTransformer, util
import numpy as np
from collections import defaultdict

# Setup
st.set_page_config(page_title="Simple Resume Matcher", layout="wide")

@st.cache_resource
def load_models():
    try:
        nlp = spacy.load("en_core_web_lg")
    except:
        from spacy.cli import download
        download("en_core_web_lg")
        nlp = spacy.load("en_core_web_lg")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return nlp, model

nlp, model = load_models()

# Read file content
def read_file(uploaded_file):
    if uploaded_file.type == "application/pdf":
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(uploaded_file.read())
            text = extract_pdf_text(tmp.name)
        os.remove(tmp.name)
        return text
    elif uploaded_file.type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"]:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.docx') as tmp:
            tmp.write(uploaded_file.read())
            text = docx2txt.process(tmp.name)
        os.remove(tmp.name)
        return text
    else:
        return uploaded_file.read().decode('utf-8', errors='ignore')

# Split text into meaningful parts
def split_text(text, part_size=300):
    doc = nlp(text)
    parts = []
    current_part = ""
    for sentence in doc.sents:
        current_part += sentence.text.strip() + " "
        if len(current_part) >= part_size:
            parts.append(current_part.strip())
            current_part = ""
    if current_part:
        parts.append(current_part.strip())
    return parts

# Find important words in job description
def analyze_job(jd_text):
    doc = nlp(jd_text)
    important_words = defaultdict(list)
    
    for entity in doc.ents:
        if entity.label_ in ["ORG", "PRODUCT", "TECH", "SKILL", "DOMAIN"]:
            important_words[entity.label_].append(entity.text)
    
    tech_words = [
        "python", "flask", "react", "aws", "docker", "kubernetes", "numpy", "pandas",
        "django", "fastapi", "node.js", "express", "typescript", "javascript",
        "html", "css", "mongodb", "postgresql", "mysql", "redis", "git",
        "github", "gitlab", "ci/cd", "jenkins", "tensorflow", "pytorch",
        "scikit-learn", "matplotlib", "seaborn", "linux", "bash", "azure",
        "gcp", "restapi", "graphql", "firebase", "lambda", "s3", "terraform",
        "ansible", "selenium", "beautifulsoup", "openai", "huggingface"
    ]
    for word in tech_words:
        if word.lower() in jd_text.lower():
            important_words["SKILL"].append(word)
    
    needs = []
    for sentence in doc.sents:
        if "require" in sentence.text.lower() or "must have" in sentence.text.lower():
            needs.append(sentence.text.strip())
    
    return {
        "important_words": dict(important_words),
        "needs": needs,
        "text_parts": split_text(jd_text)
    }

# Analyze resume content
def analyze_resume(resume_text):
    doc = nlp(resume_text)
    sections = {"experience": [], "skills": [], "education": [], "projects": []}
    current_section = None
    
    for line in resume_text.split('\n'):
        line_lower = line.lower().strip()
        if "experience" in line_lower:
            current_section = "experience"
        elif "skills" in line_lower:
            current_section = "skills"
        elif "education" in line_lower:
            current_section = "education"
        elif "projects" in line_lower:
            current_section = "projects" 
        if current_section and line.strip():
            sections[current_section].append(line.strip())
    
    skills = []
    for token in doc:
        if token.pos_ == "NOUN" and len(token.text) > 3:
            skills.append(token.text.lower())
    
    return {
        "sections": sections,
        "skills": list(set(skills)),
        "text_parts": split_text(resume_text)
    }

# Compare job and resume
def compare_texts(job_parts, resume_parts, resume_sections):
    job_vectors = model.encode(job_parts, convert_to_tensor=True)
    resume_vectors = model.encode(resume_parts, convert_to_tensor=True)
    scores = util.cos_sim(job_vectors, resume_vectors)
    
    # Give more weight to experience and skills
    weights = []
    for part in resume_parts:
        important_sections = "\n".join(resume_sections["experience"] + resume_sections["skills"])
        if part in important_sections:
            weights.append(1.2)
        else:
            weights.append(1.0)
    
    best_matches = []
    for i in range(len(job_parts)):
        weighted_scores = scores[i] * np.array(weights)
        best_idx = np.argmax(weighted_scores)
        best_matches.append({
            "job_part": job_parts[i],
            "resume_part": resume_parts[best_idx],
            "score": weighted_scores[best_idx].item()
        })
    
    total_score = sum(match["score"] for match in best_matches) / len(best_matches)
    return {
        "total_score": total_score * 100, 
        "matches": sorted(best_matches, key=lambda x: x["score"], reverse=True)
    }

# Give improvement tips
def get_tips(job_analysis, resume_analysis, matches):
    tips = []
    
    # Check missing skills
    job_skills = set()
    for skill_list in job_analysis["important_words"].values():
        for skill in skill_list:
            job_skills.add(skill.lower())
    
    resume_skills = set(resume_analysis["skills"])
    missing_skills = job_skills - resume_skills
    
    if missing_skills:
        tips.append({
            "title": "Missing Skills",
            "description": "These skills are in the job but not in your resume:",
            "items": list(missing_skills)
        })
    
    # Check weak matches
    weak_matches = [m for m in matches if m["score"] < 0.5]
    if weak_matches:
        tips.append({
            "title": "Weak Matches",
            "description": "These job parts don't match well with your resume:",
            "items": [m["job_part"][:100] + "..." for m in weak_matches]
        })
    
    # Check unmet requirements
    covered_needs = set()
    for match in matches:
        for need in job_analysis["needs"]:
            if need in match["job_part"]:
                covered_needs.add(need)
    missing_needs = set(job_analysis["needs"]) - covered_needs
    
    if missing_needs:
        tips.append({
            "title": "Missing Requirements",
            "description": "These job requirements aren't clearly addressed:",
            "items": list(missing_needs)
        })

    return tips

# Main app
def main():
    st.title("Simple Resume Matcher")
    st.write("See how well your resume matches a job description")
    
    col1, col2 = st.columns(2)
    with col1:
        job_file = st.file_uploader("Job Description", type=['pdf', 'docx', 'txt'])
    with col2:
        resume_file = st.file_uploader("Your Resume", type=['pdf', 'docx', 'txt'])
    
    if st.button("Check Match"):
        if not job_file or not resume_file:
            st.error("Please upload both files")
            return
        
        with st.spinner("Analyzing..."):
            job_text = read_file(job_file)
            resume_text = read_file(resume_file)
            
            job_info = analyze_job(job_text)
            resume_info = analyze_resume(resume_text)
            
            results = compare_texts(job_info["text_parts"], resume_info["text_parts"], resume_info["sections"])
            tips = get_tips(job_info, resume_info, results["matches"])
            
            # Show only total score and tips
            st.subheader(f"Overall Match Score: {results['total_score']:.1f}%")
            
            st.markdown("## Improvement Tips")
            if not tips:
                st.success("Great match! Your resume covers the job well.")
            else:
                for tip in tips:
                    st.markdown(f"### {tip['title']}")
                    st.write(tip['description'])
                    for item in tip['items']:
                        st.write(f"- {item}")

main()
