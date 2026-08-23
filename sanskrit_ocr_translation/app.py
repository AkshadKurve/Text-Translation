import streamlit as st
import numpy as np
import cv2
import time
from PIL import Image

from src.preprocessing import preprocess_basic, preprocess_adaptive, preprocess_otsu
from src.ocr import BaselineTesseractOCR, ConcurrentDeepLearningOCR
from src.postprocess import postprocess_text
from src.translate import SanskritToEnglishTranslator
from src.segmentation import segment_zones, remove_shirorekha

st.set_page_config(page_title="Sanskrit Vision", layout="wide")

@st.cache_resource
def load_tesseract_model():
    return BaselineTesseractOCR(lang="san+eng")

@st.cache_resource
def load_cnn_model():
    return ConcurrentDeepLearningOCR()

@st.cache_resource
def load_translation_model():
    return SanskritToEnglishTranslator()

tesseract_model = load_tesseract_model()
cnn_model = load_cnn_model()
translation_model = load_translation_model()

st.title("Sanskrit Vision")
st.subheader("Handwritten Sanskrit Recognition & Translation")

tabs = st.tabs(["Home", "OCR", "Translation", "Evaluation", "About"])

with tabs[0]:
    st.header("Home")
    st.write("Welcome to Sanskrit Vision, an end-to-end system for recognizing and translating handwritten Sanskrit Devanagari script.")
    st.write("Navigate to the **OCR** tab to upload an image and perform recognition.")

with tabs[1]:
    st.header("OCR Pipeline")
    uploaded_file = st.file_uploader("Upload Sanskrit Image", type=['png', 'jpg', 'jpeg'])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        image_np = np.array(image)
        
        st.subheader("Original Image")
        st.image(image_np, width='stretch')
        
        col1, col2 = st.columns(2)
        with col1:
            prep_method = st.selectbox("Preprocessing Method", ["Basic", "Adaptive", "Otsu"])
        with col2:
            ocr_engine_choice = st.selectbox("OCR Engine", ["Baseline Tesseract", "Concurrent CNN (Framework)"])
            
        show_segmentation = st.checkbox("Show intermediate segmentation (Zone-wise)")
        
        if st.button("Run OCR"):
            with st.spinner("Processing..."):
                start_time = time.time()
                
                # Preprocessing
                if prep_method == "Basic":
                    prep_img = preprocess_basic(image_np)
                elif prep_method == "Adaptive":
                    prep_img = preprocess_adaptive(image_np)
                else:
                    prep_img = preprocess_otsu(image_np)
                
                st.subheader("Preprocessed Image")
                st.image(prep_img, width='stretch')
                
                if show_segmentation:
                    st.subheader("Zone-wise Segmentation")
                    zones = segment_zones(prep_img)
                    z_col1, z_col2, z_col3 = st.columns(3)
                    z_col1.image(zones["upper"], caption="Upper Zone")
                    z_col2.image(zones["middle"], caption="Middle Zone")
                    z_col3.image(zones["lower"], caption="Lower Zone")
                
                # OCR
                ocr_start = time.time()
                if ocr_engine_choice == "Baseline Tesseract":
                    ocr_result = tesseract_model.recognize(prep_img)
                else:
                    ocr_result = cnn_model.recognize(prep_img)
                ocr_end = time.time()
                
                # Post-processing
                cleaned_text = postprocess_text(ocr_result["text"])
                
                end_time = time.time()
                
                st.subheader("Recognized Sanskrit")
                if ocr_engine_choice == "Concurrent CNN (Framework)":
                    st.info("Note: The Concurrent CNN uses mock/stub models until weights are provided.")
                    
                st.text_area("Raw OCR Output", ocr_result["text"], height=100)
                st.text_area("Cleaned Sanskrit", cleaned_text, height=100)
                
                col1, col2 = st.columns(2)
                col1.metric("Confidence", f"{ocr_result['confidence']:.2%}")
                col2.metric("Processing Time", f"{(end_time - start_time):.2f}s")
                
                st.session_state['cleaned_sanskrit'] = cleaned_text
                
                st.download_button("Download Recognized Text", cleaned_text, file_name="recognized_sanskrit.txt")

with tabs[2]:
    st.header("Translation Pipeline")
    
    source_text = st.session_state.get('cleaned_sanskrit', "")
    text_to_translate = st.text_area("Sanskrit Text", source_text, height=150)
    
    if st.button("Translate to English"):
        if text_to_translate:
            with st.spinner("Translating..."):
                start_time = time.time()
                translation = translation_model.translate(text_to_translate)
                end_time = time.time()
                
                st.subheader("English Translation")
                st.write(translation)
                st.metric("Translation Time", f"{(end_time - start_time):.2f}s")
                
                st.download_button("Download Translation", translation, file_name="english_translation.txt")
        else:
            st.warning("Please provide Sanskrit text to translate.")

with tabs[3]:
    st.header("Evaluation")
    st.info("Evaluation features (CER, WER, BLEU, chrF) will be implemented here.")

with tabs[4]:
    st.header("About")
    st.write("This project implements a Systematic Framework for Sanskrit Character Recognition Using Deep Learning.")
    st.write("**Technology Stack:** Streamlit, OpenCV, Tesseract, PyTorch")
