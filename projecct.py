import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import re
import nltk
import string
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
import warnings
import numpy as np

warnings.filterwarnings("ignore")
nltk.download('punkt')
nltk.download('stopwords')
@st.cache_data
def load_data():
    df = pd.read_csv(r'C:\Users\HP\OneDrive\Desktop\c\aiproject\resume_dataset_job_skills.csv', encoding='utf-8')
    df['cleaned_resume'] = df['Resume'].apply(clean_resume)
    return df

# --- Resume Cleaner ---
def clean_resume(text):
    text = re.sub(r"http\S+|www\S+|https\S+", ' ', text)  # Remove URLs
    text = re.sub(r'\@w+|\#', ' ', text)  # Remove mentions and hashtags
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)  # Remove non-ASCII characters
    text = re.sub(r'[^\w\s]', ' ', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces
    return text.lower()

# --- Extract Text from PDF ---
def extract_text_from_pdf(pdf_file):
    doc = fitz.open(stream=pdf_file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()
    return text

# --- Extract Skills Based on Section Heading ---
def extract_skills_from_section(text, section_name="skills"):
    # Regex to find the 'Skills' section and capture text under it
    skill_section_pattern = r'(?i)(\bskills\b|skills\s*:)(.*?)(\n\s*\n|\Z)'  # Case insensitive
    match = re.search(skill_section_pattern, text, re.DOTALL)

    if match:
        skills_text = match.group(2)
        skills_text = clean_resume(skills_text)  # Clean the text
        return skills_text
    else:
        return None

# --- Streamlit App ---
st.title("📄 Resume Scorer & Category Analyzer")
st.write("Upload your resume and get skills extracted along with a relevance score for a selected job category.")

# Load dataset
resume_df = load_data()

# Encode Categories
le = LabelEncoder()
resume_df['Category_encoded'] = le.fit_transform(resume_df['Category'])

# Vectorize cleaned resumes
tfidf = TfidfVectorizer(max_features=1500, stop_words='english')
X_all = tfidf.fit_transform(resume_df['cleaned_resume'])
y_all = resume_df['Category_encoded']

# Train model
model = OneVsRestClassifier(KNeighborsClassifier(n_neighbors=5))
model.fit(X_all, y_all)

# Upload PDF
uploaded_file = st.file_uploader("Upload your resume in PDF format", type=["pdf"])

if uploaded_file is not None:
    # Extract and clean text from resume
    raw_text = extract_text_from_pdf(uploaded_file)
    
    # Extract skills section from the resume
    skills_text = extract_skills_from_section(raw_text)

    if skills_text:
        # Clean and tokenize skills (if found)
        skills = nltk.word_tokenize(skills_text)
        skills = [word for word in skills if word.isalpha() and word not in string.punctuation]
        
        st.subheader("🔍 Extracted Skills from Resume:")
        if skills:
            st.write(", ".join(skills))
        else:
            st.write("No skills found under the 'Skills' section.")
    else:
        st.subheader("No 'Skills' Section Found")
        st.write("The 'Skills' section was not found in this resume.")

    # Choose category
    selected_category = st.selectbox("Select the job category you are targeting:", le.classes_)
    selected_index = le.transform([selected_category])[0]

    # Category feature vectors
    y_all_array = y_all.to_numpy() if isinstance(y_all, pd.Series) else y_all
    category_vectors = X_all[y_all_array == selected_index]

    # Calculate similarity score using cosine similarity
    from sklearn.metrics.pairwise import cosine_similarity
    user_vector = tfidf.transform([clean_resume(raw_text)])

    # Get similarity score with the category vectors
    sims = cosine_similarity(user_vector, category_vectors)

    # If there is only one similarity score, extract the scalar value and multiply by 100 for percentage
    relevance_score = np.mean(sims.flatten()) * 100  # Flatten to 1D if it's a 2D array

    st.subheader("📊 Resume Relevance Score")
    st.write(f"**{relevance_score:.2f}%** relevant to category: **{selected_category}**")

    # Suggestions: most common category keywords not in resume
    category_texts = resume_df[resume_df['Category'] == selected_category]['cleaned_resume'].str.cat(sep=" ")
    category_words = nltk.FreqDist(nltk.word_tokenize(category_texts.lower()))
    top_keywords = [word for word, _ in category_words.most_common(50) if word.isalpha() and word not in string.punctuation]

    missing_keywords = [kw for kw in top_keywords if kw not in raw_text.lower()]
    st.subheader("💡 Suggestions to Improve Resume")
    if missing_keywords:
        st.write("Consider including the following relevant terms or skills:")
        st.write(", ".join(missing_keywords[:15]))
    else:
        st.write("Your resume already contains most relevant keywords for this category. Great job!")
