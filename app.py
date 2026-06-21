import streamlit as st
import fitz
import docx
import pytesseract
from PIL import Image
from flashtext import KeywordProcessor
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import spacy
import re

TAXONOMY = {
    "languages": ["python", "java", "javascript", "c++", "ruby", "go", "rust", "typescript"],
    "frameworks": ["react", "angular", "django", "flask", "spring boot", "node.js", "express", "vue.js"],
    "tools_devops": ["aws", "docker", "kubernetes", "azure", "gcp", "jenkins", "git", "linux", "terraform"],
    "databases": ["postgresql", "mysql", "mongodb", "redis", "elasticsearch", "cassandra", "oracle"]
}

@st.cache_resource
def load_models():
    kp = KeywordProcessor()
    for category, skills in TAXONOMY.items():
        for skill in skills:
            kp.add_keyword(skill, (category, skill))
            
    encoder = SentenceTransformer('all-MiniLM-L6-v2')
    nlp = spacy.load("en_core_web_sm")
    
    flat_skills = []
    skill_mapping = []
    for category, skills in TAXONOMY.items():
        for skill in skills:
            flat_skills.append(skill)
            skill_mapping.append((category, skill))
            
    embeddings = encoder.encode(flat_skills)
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(embeddings)
    index.add(embeddings)
    
    cat_names = ["programming language", "software framework library", "devops cloud deployment tool", "database management system"]
    cat_embeddings = encoder.encode(cat_names)
    faiss.normalize_L2(cat_embeddings)
    cat_index = faiss.IndexFlatIP(dimension)
    cat_index.add(cat_embeddings)
    cat_keys = ["languages", "frameworks", "tools_devops", "databases"]
    
    return kp, encoder, index, skill_mapping, nlp, cat_index, cat_keys

def extract_text(uploaded_file):
    filename = uploaded_file.name.lower()
    text = ""
    if filename.endswith(".pdf"):
        file_bytes = uploaded_file.read()
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        for page in doc:
            page_text = page.get_text()
            if not page_text.strip():
                pix = page.get_pixmap()
                img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                page_text = pytesseract.image_to_string(img)
            text += page_text + "\n"
    elif filename.endswith(".docx"):
        doc = docx.Document(uploaded_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif filename.endswith(".txt"):
        text = uploaded_file.read().decode("utf-8")
    elif filename.endswith((".png", ".jpg", ".jpeg")):
        image = Image.open(uploaded_file)
        text = pytesseract.image_to_string(image)
    return text.lower()

def parse_resume(text, kp, encoder, index, skill_mapping, nlp, cat_index, cat_keys, threshold=0.82, cat_threshold=0.75):
    results = {k: set() for k in cat_keys}
    
    exact_matches = kp.extract_keywords(text)
    for category, skill in exact_matches:
        results[category].add(skill)
        
    doc = nlp(text)
    potential_skills = set()
    
    for ent in doc.ents:
        if ent.label_ in ["ORG", "PRODUCT", "WORK_OF_ART"]:
            clean_ent = re.sub(r'[^a-z0-9\s#\+]', '', ent.text.strip().lower())
            if len(clean_ent) > 2 and clean_ent not in [s[1] for s in exact_matches]:
                potential_skills.add(clean_ent)
                
    for token in doc:
        if token.pos_ in ["PROPN", "NOUN"]:
            clean_tok = re.sub(r'[^a-z0-9\s#\+]', '', token.text.strip().lower())
            if len(clean_tok) > 2 and clean_tok not in [s[1] for s in exact_matches]:
                potential_skills.add(clean_tok)

    potential_skills = list(potential_skills)
    if potential_skills:
        query_embeddings = encoder.encode(potential_skills)
        faiss.normalize_L2(query_embeddings)
        
        similarities, indices = index.search(query_embeddings, 1)
        cat_sims, cat_indices = cat_index.search(query_embeddings, 1)
        
        for i, sim in enumerate(similarities):
            if sim[0] >= threshold:
                match_idx = indices[i][0]
                category, standard_skill = skill_mapping[match_idx]
                results[category].add(standard_skill)
            elif cat_sims[i][0] >= cat_threshold:
                matched_cat = cat_keys[cat_indices[i][0]]
                results[matched_cat].add(potential_skills[i])
                
    return {k: list(v) for k, v in results.items()}

st.set_page_config(page_title="Universal Hybrid Parsing Engine", layout="wide")
kp, encoder, index, skill_mapping, nlp, cat_index, cat_keys = load_models()

st.title("Universal Deterministic Resume Parsing")

uploaded_file = st.file_uploader("Upload Resume", type=["pdf", "docx", "txt", "png", "jpg", "jpeg"])

if uploaded_file:
    if st.button("Run Extraction Pipeline"):
        with st.spinner("Executing Universal Extraction, NLP, and Vector Search..."):
            raw_text = extract_text(uploaded_file)
            final_json = parse_resume(raw_text, kp, encoder, index, skill_mapping, nlp, cat_index, cat_keys)
            
            st.success("Extraction Complete")
            
            cols = st.columns(4)
            for idx, (category, skills) in enumerate(final_json.items()):
                with cols[idx]:
                    st.markdown(f"### {category.replace('_', ' ').title()}")
                    for s in skills:
                        st.markdown(f"- {s.title()}")