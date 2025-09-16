import streamlit as st
import spacy
import docx2txt
from sentence_transformers import SentenceTransformer, util
import numpy as np
from collections import defaultdict
import fitz  # PyMuPDF
import pandas as pd
import re
import nltk
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics.pairwise import cosine_similarity
import warnings

# --- Initial Setup ---
st.set_page_config(page_title="Intelligent Resume Analyzer", layout="wide")
warnings.filterwarnings("ignore")

# --- Constants ---
DATA_PATH = 'resume_dataset_job_skills.csv'

# --- NLTK Downloads ---
# def download_nltk_resources():
#     resources = {"punkt": "tokenizers/punkt", "stopwords": "corpora/stopwords"}
#     for resource_name, resource_path in resources.items():
#         try:
#             nltk.data.find(resource_path)
#         except LookupError:
#             with st.spinner(f"Downloading required NLTK resource: '{resource_name}'..."):
#                 nltk.download(resource_name, quiet=True)

# download_nltk_resources()

# --- MODEL & DATA LOADING (Cached for performance) ---

@st.cache_resource
def load_matcher_models():
    try:
        nlp = spacy.load("en_core_web_lg")
    except OSError:
        st.error("SpaCy model 'en_core_web_lg' not found. Please run 'python -m spacy download en_core_web_lg' in your terminal.")
        st.stop()
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return nlp, model

# CORRECTED DATA PREPARATION LOGIC
@st.cache_data
def load_and_prep_data():
    """Loads, cleans, and encodes the data in one step to ensure the DataFrame is complete."""
    try:
        df = pd.read_csv(DATA_PATH, encoding='utf-8')
    except FileNotFoundError:
        st.error(f"Dataset file not found. Please make sure '{DATA_PATH}' is in the same directory as the script.")
        st.stop()
    
    df['cleaned_resume'] = df['Resume'].apply(lambda text: re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', str(text))).strip().lower())
    
    le = LabelEncoder()
    df['Category_encoded'] = le.fit_transform(df['Category'])
    return df, le

@st.cache_resource
def train_category_model(_df):
    """Trains the model using the pre-prepared DataFrame."""
    tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
    X_all = tfidf.fit_transform(_df['cleaned_resume'])
    y_all = _df['Category_encoded']
    
    model = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5))
    model.fit(X_all, y_all)
    return tfidf, model

# --- HELPER FUNCTIONS ---

def read_file_content(uploaded_file):
    try:
        if uploaded_file.type == "application/pdf":
            doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
            return "".join(page.get_text() for page in doc)
        elif uploaded_file.type in ["application/vnd.openxmlformats-officedocument.wordprocessingml.document", "application/msword"]:
            return docx2txt.process(uploaded_file)
        else:
            return uploaded_file.read().decode('utf-8', errors='ignore')
    except Exception as e:
        st.error(f"Error reading file '{uploaded_file.name}': {e}")
        return ""

# === Functions for Mode 1: Job Description Matcher ===
def split_text(text, nlp, part_size=300):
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

def analyze_job(jd_text, nlp):
    doc = nlp(jd_text)
    tech_keywords = [
        "python", "java", "c++", "javascript", "react", "angular", "node.js",
        "sql", "nosql", "mongodb", "postgresql", "aws", "azure", "gcp", "docker",
        "kubernetes", "ci/cd", "git", "agile", "scrum", "machine learning",
        "tensorflow", "pytorch", "pandas", "numpy", "data analysis"
    ]
    important_words = defaultdict(list)
    for keyword in tech_keywords:
        if re.search(r'\b' + re.escape(keyword) + r'\b', jd_text.lower()):
            important_words["SKILL"].append(keyword)
    needs = [sent.text.strip() for sent in doc.sents if "require" in sent.text.lower() or "must have" in sent.text.lower()]
    return {"important_words": dict(important_words), "needs": needs, "text_parts": split_text(jd_text, nlp)}

def analyze_resume(resume_text, nlp):
    return {"text_parts": split_text(resume_text, nlp)}

def compare_texts(job_parts, resume_parts, model):
    if not job_parts or not resume_parts: return {"total_score": 0, "matches": []}
    job_vectors = model.encode(job_parts, convert_to_tensor=True)
    resume_vectors = model.encode(resume_parts, convert_to_tensor=True)
    scores = util.cos_sim(job_vectors, resume_vectors)
    best_matches = [{"job_part": job_parts[i], "resume_part": resume_parts[np.argmax(scores[i])], "score": scores[i][np.argmax(scores[i])].item()} for i in range(len(job_parts))]
    total_score = sum(match["score"] for match in best_matches) / len(best_matches) if best_matches else 0
    return {"total_score": total_score * 100, "matches": sorted(best_matches, key=lambda x: x["score"], reverse=True)}

def get_tips(job_analysis, resume_text, matches):
    tips = []
    job_skills = set(skill.lower() for skill_list in job_analysis.get("important_words", {}).values() for skill in skill_list)
    resume_lower = resume_text.lower()
    missing_skills = [skill for skill in job_skills if skill not in resume_lower]
    if missing_skills:
        tips.append({"title": "Missing Keywords", "description": "Consider adding these keywords from the job description to your resume if you have experience with them:", "items": list(set(missing_skills))})
    weak_matches = [m for m in matches if m["score"] < 0.4]
    if weak_matches:
        tips.append({"title": "Weakly Matched Sections", "description": "Your resume could better reflect these parts of the job description. Try rephrasing your experience using similar language.", "items": [m["job_part"][:150] + "..." for m in weak_matches[:3]]})
    unmet_needs = [need for need in job_analysis.get("needs", []) if not any(need.lower() in m["resume_part"].lower() for m in matches)]
    if unmet_needs:
        tips.append({"title": "Unaddressed Requirements", "description": "These explicit requirements from the job description don't seem to be directly addressed in your resume:", "items": unmet_needs})
    return tips

# === Functions for Mode 2: Category Analyzer ===
def clean_resume_text(text):
    text = re.sub(r"http\S+|www\S+|https\S+", ' ', str(text), flags=re.MULTILINE)
    text = re.sub(r'\@\w+|\#', ' ', text)
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text.lower()

# --- MAIN APPLICATION ---
def main():
    st.title("📄 Intelligent Resume Analyzer")
    st.write("Two modes to analyze your resume: match against a specific job description or score it for a general job category.")

    analysis_type = st.radio("Choose Analysis Mode:", ("Match with a Specific Job Description", "Analyze against a Job Category"), horizontal=True)

    # --- MODE 1: JD Matcher ---
    if analysis_type == "Match with a Specific Job Description":
        st.header("Mode 1: Match Resume to Job Description")
        col1, col2 = st.columns(2)
        with col1:
            job_file = st.file_uploader("Upload Job Description", type=['pdf', 'docx', 'txt'], key="jd_uploader")
        with col2:
            resume_file = st.file_uploader("Upload Your Resume", type=['pdf', 'docx', 'txt'], key="resume_uploader_mode1")
        
        if st.button("Check Match", key="match_button"):
            if not job_file or not resume_file:
                st.error("Please upload both a job description and a resume.")
                return
            
            with st.spinner("Loading models and analyzing files..."):
                nlp, model = load_matcher_models()
                job_text = read_file_content(job_file)
                resume_text = read_file_content(resume_file)
                if not job_text or not resume_text:
                    st.warning("Could not read content from one or both files. Please check the files and try again.")
                    return
                job_info = analyze_job(job_text, nlp)
                resume_info = analyze_resume(resume_text, nlp)
                results = compare_texts(job_info["text_parts"], resume_info["text_parts"], model)
                tips = get_tips(job_info, resume_text, results["matches"])

            st.success("Analysis Complete!")
            st.subheader(f"Overall Match Score: {results['total_score']:.1f}%")
            st.markdown("---")
            st.markdown("### Improvement Suggestions")
            if not tips:
                st.success("Excellent match! Your resume aligns well with the job description.")
            else:
                for tip in tips:
                    with st.expander(f"**{tip['title']}**", expanded=True):
                        st.write(tip['description'])
                        for item in tip['items']:
                            st.write(f"- {item}")
    
    # --- MODE 2: Category Analyzer ---
    elif analysis_type == "Analyze against a Job Category":
        st.header("Mode 2: Analyze Resume for a Job Category")
        
        # CORRECTED CALL ORDER
        df, le = load_and_prep_data()
        tfidf, category_model = train_category_model(df)
        
        resume_file_2 = st.file_uploader("Upload Your Resume", type=["pdf", "docx", "txt"], key="resume_uploader_mode2")
        
        if resume_file_2:
            raw_text = read_file_content(resume_file_2)
            if not raw_text:
                st.warning("Could not read content from the uploaded resume. Please try a different file.")
                return

            cleaned_text = clean_resume_text(raw_text)
            all_categories = sorted(le.classes_)
            selected_category = st.selectbox("Choose the category you are applying for:", all_categories)
            
            if st.button("Get Score and Suggestions", key="score_button"):
                selected_index = le.transform([selected_category])[0]
                category_resumes = df[df['Category_encoded'] == selected_index]['cleaned_resume']

                if category_resumes.empty:
                    st.error(f"Could not calculate score. No sample resumes found for the '{selected_category}' category in the dataset.")
                else:
                    with st.spinner("Calculating score..."):
                        user_vector = tfidf.transform([cleaned_text])
                        category_vectors = tfidf.transform(category_resumes)
                        sim_scores = cosine_similarity(user_vector, category_vectors)
                        relevance_score = np.mean(sim_scores.flatten()) * 100

                        st.subheader("📊 Resume Relevance Score")
                        st.progress(int(relevance_score))
                        st.metric(label="Relevance to " + selected_category, value=f"{relevance_score:.2f}%")
                        
                        st.markdown("---")
                        st.subheader("💡 Suggestions to Improve Your Resume for this Category")
                        
                        category_texts = category_resumes.str.cat(sep=" ")
                        category_words = pd.Series(nltk.word_tokenize(category_texts)).value_counts()
                        top_keywords = category_words.head(50).index.tolist()
                        resume_tokens = set(nltk.word_tokenize(cleaned_text))
                        missing_keywords = [kw for kw in top_keywords if kw not in resume_tokens and len(kw) > 2 and kw.isalpha()]

                        if missing_keywords:
                            st.info("Consider including the following relevant terms or skills if they match your experience:")
                            st.write(", ".join(missing_keywords[:20]))
                        else:
                            st.success("Great job! Your resume already contains many of the top keywords for this category.")

if __name__ == '__main__':
    main()