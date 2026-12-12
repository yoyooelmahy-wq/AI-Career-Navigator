# AI Career Navigator

## Project Overview
AI Career Navigator is an AI-powered career guidance platform
that analyzes users' resumes and recommends suitable career
paths and relevant online courses.

## Main Features
- Upload resumes in PDF, DOCX, or TXT formats.
- Extract skills from resume text.
- Recommend suitable occupations using semantic similarity.
- Recommend relevant Coursera courses.
- Use a fine-tuned Sentence Transformer model.
- Use a Cross-Encoder for ranking career recommendations.
- Download career analysis reports.

## Technologies Used
- Python
- Streamlit
- NLP
- Sentence Transformers
- Cross-Encoder
- NumPy
- Pandas
- PyArrow

## Project Structure
```text
AI-Career-Navigator/
├── app.py
├── requirements.txt
├── README.md
└── artifacts/
    ├── fine_tuned_model/
    ├── onet_jobs.parquet
    ├── coursera_courses.parquet
    ├── job_embeddings.npy
    └── course_embeddings.npy
```

## Installation

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd AI-Career-Navigator
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
streamlit run app.py
```

## Model Information
The application uses a locally stored fine-tuned
Sentence Transformer model and a Cross-Encoder
for reranking career recommendations.

The Cross-Encoder is downloaded from Hugging Face
when first needed.

## Usage
1. Open the application.
2. Upload your resume.
3. Analyze your skills.
4. Explore recommended occupations.
5. Discover relevant courses.
6. Download your career analysis report.
