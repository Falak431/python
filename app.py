import streamlit as st
import pickle
import docx  
import PyPDF2  
import re
import string
import numpy as np

from sklearn.preprocessing import LabelEncoder


import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer 

# Load pre-trained models and vectorizer
knc = pickle.load(open('knc.pkl', 'rb'))
tfidf = pickle.load(open('tfidf.pkl', 'rb'))

label_classes = [
    'Advocate', 'Arts', 'Automation Testing', 'Blockchain', 'Business Analyst',
    'Civil Engineer', 'Data Science', 'Database', 'DevOps Engineer', 'DotNet Developer',
    'ETL Developer', 'Electrical Engineering', 'HR', 'Hadoop', 'Health and fitness',
    'Java Developer', 'Mechanical Engineer', 'Network Security Engineer', 'Operations Manager',
    'PMO', 'Python Developer', 'SAP Developer', 'Sales', 'Testing', 'Web Designing'
]

le = LabelEncoder()
le.classes_ = np.array(label_classes)

# 🧼 Resume cleaning function
def cleanResume(txt):
    cleanText = re.sub(r'http\S+\s', ' ', txt)
    cleanText = re.sub(r'#\S+\s', ' ', cleanText)
    cleanText = re.sub(r'@\S+', ' ', cleanText)
    cleanText = re.sub(r'[%s]' % re.escape(string.punctuation), ' ', cleanText)
    cleanText = re.sub(r'[^\x00-\x7f]', ' ', cleanText)
    cleanText = re.sub(r'\s+', ' ', cleanText).strip()

    tokenizer = nltk.tokenize.RegexpTokenizer(r'\w+')
    tokens = tokenizer.tokenize(cleanText)
    words = [word.lower() for word in tokens]

    stop_words = stopwords.words('english')
    words = [word for word in words if word not in stop_words]

    wn = WordNetLemmatizer()
    lemm_text = [wn.lemmatize(word) for word in words]
    return ' '.join(lemm_text)

# 🧾 File extractors
def extract_text_from_pdf(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ''
    for page in pdf_reader.pages:
        text += page.extract_text() or ''
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return '\n'.join([p.text for p in doc.paragraphs])

def extract_text_from_txt(file):
    content = file.read()
    try:
        return content.decode('utf-8')
    except UnicodeDecodeError:
        return content.decode('latin-1')

# 📤 Unified file handler
def handle_file_upload(uploaded_file):
    ext = uploaded_file.name.split('.')[-1].lower()
    if ext == 'pdf':
        return extract_text_from_pdf(uploaded_file)
    elif ext == 'docx':
        return extract_text_from_docx(uploaded_file)
    elif ext == 'txt':
        return extract_text_from_txt(uploaded_file)
    else:
        raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")

# 🔍 Prediction function
def pred(input_resume):
    cleaned_text = cleanResume(input_resume)
    vectorized_text = tfidf.transform([cleaned_text]).toarray()
    predicted_category = knc.predict(vectorized_text)
    return le.inverse_transform(predicted_category)[0]

# 🌐 Streamlit app
def main():
    st.set_page_config(page_title="Resume Screening", page_icon="", layout="wide")
    st.title("Resume Category Prediction App")
    st.markdown("Upload a resume in PDF, TXT, or DOCX format and get the predicted job category.")

    uploaded_file = st.file_uploader("Upload a Resume", type=["pdf", "docx", "txt"])

    if uploaded_file:
        try:
            resume_text = handle_file_upload(uploaded_file)
            st.success("✅ Text successfully extracted from resume.")

            if st.checkbox("Show extracted text"):
                st.text_area("Extracted Resume Text", resume_text, height=300)

            st.subheader("Predicted Category")
            category = pred(resume_text)
            st.write(f"The predicted category of the uploaded resume is: **{category}**")

        except Exception as e:
            st.error(f"Error: {str(e)}")

if __name__ == "__main__":
    main()
