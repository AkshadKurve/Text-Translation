# Sanskrit Vision

## Overview
Sanskrit Vision is an end-to-end system for recognizing and translating handwritten Sanskrit Devanagari script. It integrates image preprocessing, Optical Character Recognition (OCR), post-processing, and neural machine translation into a unified pipeline accessible via a Streamlit web interface.

## Problem Statement
Handwritten Sanskrit documents are a vast repository of knowledge. Digitizing and translating these low-resource scripts remains challenging due to complex characters (compound characters, Shirorekha), lack of standardized datasets, and limited robust OCR models tailored for handwritten Devanagari.

## Key Features
- **Image Preprocessing:** Grayscale, binarization, denoising, contrast enhancement.
- **OCR Engine:** Pluggable OCR interface (defaulting to Tesseract).
- **Post-Processing:** Unicode normalization, Devanagari punctuation (danda) correction.
- **Translation Engine:** Pluggable translation interface.
- **Web UI:** Interactive Streamlit app for real-time inference and evaluation.

## Architecture
See `docs/architecture/system_architecture.md` for full details. The system follows a modular pipeline: `Input -> Preprocess -> OCR -> Clean -> Translate -> Output`.

## Running Locally
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Ensure Tesseract OCR is installed on your system.
4. Run the app: `streamlit run app.py`

## Project Structure
- `app.py`: Streamlit entry point.
- `src/`: Core logic (preprocessing, OCR, translation, post-processing).
- `scripts/`: Data preparation and evaluation scripts.
- `tests/`: Pytest suite.
- `docs/`: Extensive project documentation.

## Limitations
- OCR accuracy depends on Tesseract baseline. Custom CNN requires a large dataset.
- Translation uses a baseline stub; an external model like IndicTrans2 should be integrated for production use.
