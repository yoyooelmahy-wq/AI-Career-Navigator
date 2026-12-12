from pathlib import Path
import ast
import io
import re
import numpy as np
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer, CrossEncoder

st.set_page_config(page_title="AI Career Navigator", page_icon="🧭", layout="wide")
BASE = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = BASE / "fine_tuned_model"


def parse_list(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(x).strip() for x in value if str(x).strip()]
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    raw = str(value).strip()
    if not raw:
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, (list, tuple)):
            return [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [x.strip() for x in raw.replace(";", ",").split(",") if x.strip()]


def extract_uploaded_text(uploaded_file):
    if uploaded_file is None:
        return ""
    filename = uploaded_file.name.lower()
    content = uploaded_file.getvalue()
    if filename.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if filename.endswith(".docx"):
        document = Document(io.BytesIO(content))
        return "\n".join(paragraph.text for paragraph in document.paragraphs)
    if filename.endswith(".txt"):
        return content.decode("utf-8", errors="ignore")
    raise ValueError("Please upload a PDF, DOCX, or TXT resume.")


@st.cache_resource(show_spinner="Loading the career models and data...")
def load_assets():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Fine-tuned model was not found. Run Part 14.9 first.")
    encoder = SentenceTransformer(str(MODEL_PATH))
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    jobs = pd.read_parquet(BASE / "onet_jobs.parquet")
    courses = pd.read_parquet(BASE / "coursera_courses.parquet")
    job_embeddings = np.load(BASE / "job_embeddings.npy")
    course_embeddings = np.load(BASE / "course_embeddings.npy")
    if len(jobs) != len(job_embeddings):
        raise ValueError("Occupation rows and job embeddings do not match.")
    if len(courses) != len(course_embeddings):
        raise ValueError("Course rows and course embeddings do not match.")
    course_skill_sets = [
        {skill.casefold() for skill in parse_list(value)} for value in courses["skills_list"]
    ]
    skill_catalog = sorted(
        {skill for value in jobs["skills_list"] for skill in parse_list(value)},
        key=len, reverse=True
    )
    return encoder, reranker, jobs, courses, job_embeddings, course_embeddings, course_skill_sets, skill_catalog


def detect_resume_skills(resume_text, skill_catalog):
    text = re.sub(r"\s+", " ", resume_text.casefold())
    detected = []
    for skill in skill_catalog:
        normalized = skill.casefold().strip()
        if len(normalized) < 2:
            continue
        pattern = r"(?<!\w)" + re.escape(normalized) + r"(?!\w)"
        if re.search(pattern, text):
            detected.append(skill)
    return sorted(set(detected), key=str.casefold)


encoder, reranker, jobs, courses, job_embeddings, course_embeddings, course_skill_sets, skill_catalog = load_assets()

st.title("AI Career Navigator")
st.write("Explore occupations that match your resume, understand your skill gaps, and build a learning plan from Coursera courses.")
st.caption("Recommendations are AI-assisted guidance based on the supplied resume and the O*NET/Coursera datasets; they are not hiring probabilities.")
st.divider()

left, right = st.columns([1.4, 1])
with left:
    uploaded_resume = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])
    pasted_resume = st.text_area("Or paste your resume text", placeholder="Paste your experience, education, projects, and skills here...", height=220)
with right:
    additional_skills = st.text_area("Additional skills (optional)", placeholder="Add skills not explicitly written in your resume...", height=115)
    top_n = st.slider("Occupations to recommend", 3, 10, 5)
    course_n = st.slider("Courses to show per occupation", 3, 10, 5)

resume_text = pasted_resume.strip()
if uploaded_resume is not None:
    try:
        extracted = extract_uploaded_text(uploaded_resume).strip()
        if extracted:
            resume_text = extracted
            st.success(f"Resume text extracted from {uploaded_resume.name}.")
        else:
            st.warning("No readable text was extracted. Try a text-based PDF or paste the resume text.")
    except Exception as error:
        st.error(f"Could not read the uploaded file: {error}")

detected_preview = detect_resume_skills(resume_text, skill_catalog) if resume_text else []
if resume_text:
    st.write(f"**Skills detected:** {len(detected_preview)}")
    st.caption(", ".join(detected_preview[:60]) if detected_preview else "No direct O*NET skill matches detected.")

if st.button("Analyze my career", type="primary", use_container_width=True):
    if not resume_text:
        st.warning("Please upload a resume or paste its text first.")
    else:
        detected = detect_resume_skills(resume_text, skill_catalog)
        extras = [x.strip() for x in additional_skills.split(",") if x.strip()]
        user_skills = {x.casefold() for x in detected + extras}
        with st.spinner("Analyzing your resume and preparing career recommendations..."):
            resume_vector = encoder.encode([resume_text], normalize_embeddings=True)
            bi_scores = (resume_vector @ job_embeddings.T).ravel()
            candidate_indices = np.argsort(-bi_scores)[:max(30, top_n)]
            rerank_pairs = [(resume_text[:4000], str(jobs.iloc[i].get("job_doc", ""))[:4000]) for i in candidate_indices]
            rerank_scores = reranker.predict(rerank_pairs)
            ranked_positions = np.argsort(-rerank_scores)[:top_n]
            chosen_indices = candidate_indices[ranked_positions]
            results = []
            for rank, (index, position) in enumerate(zip(chosen_indices, ranked_positions), start=1):
                job = jobs.iloc[index]
                job_skills = parse_list(job.get("skills_list", []))
                job_skill_set = {x.casefold() for x in job_skills}
                matched = sorted(user_skills & job_skill_set)
                missing = sorted(job_skill_set - user_skills)
                query = ", ".join(missing[:30]) if missing else f"{job.get('Title', '')} {resume_text[:500]}"
                query_vector = encoder.encode([query], normalize_embeddings=True)
                semantic_scores = (query_vector @ course_embeddings.T).ravel()
                if missing:
                    missing_set = set(missing)
                    coverage = np.array([len(s & missing_set) / len(missing_set) for s in course_skill_sets])
                else:
                    coverage = np.zeros(len(courses), dtype=float)
                course_scores = 0.70 * semantic_scores + 0.30 * coverage if missing else semantic_scores
                course_order = np.argsort(-course_scores)
                course_rows = []
                for ci in course_order:
                    course = courses.iloc[ci]
                    skills = parse_list(course.get("skills_list", []))
                    covered = sorted({x.casefold() for x in skills if x.casefold() in set(missing)})
                    course_rows.append({
                        "Course": course.get("course_name", course.get("course_title", "Course")),
                        "Difficulty": course.get("course_difficulty", "Not specified"),
                        "Rating": course.get("course_rating", np.nan),
                        "Match score": round(float(course_scores[ci]), 4),
                        "Missing skills covered": ", ".join(covered),
                        "Coverage count": len(covered),
                        "Course URL": course.get("course_url", "")
                    })
                required_count = len(job_skill_set)
                skill_coverage = len(matched) / required_count if required_count else 0.0
                results.append({
                    "rank": rank, "title": str(job.get("Title", "Occupation")),
                    "soc": str(job.get("O*NET-SOC Code", "")),
                    "zone": job.get("Job Zone", "Not available"),
                    "description": str(job.get("Description", "No description available.")),
                    "bi_score": float(bi_scores[index]),
                    "rerank_score": float(rerank_scores[position]),
                    "matched": matched, "missing": missing,
                    "skill_coverage": skill_coverage,
                    "courses": course_rows
                })
        st.session_state["career_results"] = results
        st.session_state["resume_detected_skills"] = sorted(user_skills)
        st.session_state["resume_text_for_report"] = resume_text[:12000]

results = st.session_state.get("career_results", [])
if results:
    st.success("Your career analysis is ready. Explore the four sections below.")
    overview_tab, compare_tab, roadmap_tab, export_tab = st.tabs([
        "Career Overview", "Compare Occupations", "Learning Roadmap", "Export Report"
    ])

    with overview_tab:
        st.subheader("Recommended occupations")
        for item in results:
            with st.expander(f"{item['rank']}. {item['title']} | O*NET {item['soc']}", expanded=(item['rank'] == 1)):
                a, b, c, d = st.columns(4)
                a.metric("Bi-Encoder similarity", f"{item['bi_score']:.3f}")
                b.metric("Cross-Encoder score", f"{item['rerank_score']:.3f}")
                c.metric("Job Zone", str(item['zone']) if pd.notna(item['zone']) else "Not available")
                d.metric("Listed-skill coverage", f"{item['skill_coverage']:.0%}")
                st.caption("Listed-skill coverage = matched skills divided by the skills listed for this occupation. It is not a probability of getting hired.")
                st.markdown("**Occupation description**")
                st.write(item["description"])
                x, y = st.columns(2)
                with x:
                    st.markdown(f"**Matched skills ({len(item['matched'])})**")
                    st.write(", ".join(item["matched"]) if item["matched"] else "No direct matches found.")
                with y:
                    st.markdown(f"**Potential skill gaps ({len(item['missing'])})**")
                    st.write(", ".join(item["missing"][:40]) if item["missing"] else "No gaps among the listed skills.")
                st.markdown("**Top recommended courses**")
                st.dataframe(pd.DataFrame(item["courses"][:course_n]), use_container_width=True, hide_index=True)

    with compare_tab:
        st.subheader("Compare your recommended occupations")
        compare_rows = []
        for item in results:
            compare_rows.append({
                "Occupation": item["title"], "O*NET-SOC": item["soc"],
                "Job Zone": item["zone"], "Bi-Encoder": round(item["bi_score"], 3),
                "Cross-Encoder": round(item["rerank_score"], 3),
                "Listed-skill coverage": f"{item['skill_coverage']:.0%}",
                "Matched skills": len(item["matched"]), "Skill gaps": len(item["missing"])
            })
        st.dataframe(pd.DataFrame(compare_rows), use_container_width=True, hide_index=True)
        st.info("Use the similarity scores to compare ranking signals, and listed-skill coverage to understand overlap. None of these values represents hiring probability.")

    with roadmap_tab:
        st.subheader("Personalized learning roadmap")
        selected_title = st.selectbox("Choose a target occupation", [x["title"] for x in results], key="roadmap_target")
        selected = next(x for x in results if x["title"] == selected_title)
        missing_set = set(selected["missing"])
        st.write(f"The roadmap below prioritizes courses that cover the largest number of currently missing listed skills for **{selected_title}**.")
        if not missing_set:
            st.success("No gaps were found among the occupation's listed skills. Review the occupation description and consider advanced learning.")
        else:
            remaining = set(missing_set)
            available = selected["courses"]
            roadmap = []
            used = set()
            for step in range(1, 7):
                best = None
                best_new = set()
                for idx, course in enumerate(available):
                    if idx in used:
                        continue
                    covered = {x.strip() for x in course["Missing skills covered"].split(",") if x.strip()}
                    newly_covered = covered & remaining
                    if len(newly_covered) > len(best_new):
                        best, best_new = idx, newly_covered
                if best is None or not best_new:
                    break
                used.add(best)
                course = available[best]
                roadmap.append({"Step": step, "Course": course["Course"], "Difficulty": course["Difficulty"], "Skills targeted": ", ".join(sorted(best_new)), "Course URL": course["Course URL"]})
                remaining -= best_new
            if roadmap:
                st.dataframe(pd.DataFrame(roadmap), use_container_width=True, hide_index=True)
                st.write(f"**Potential skills covered by this roadmap:** {len(missing_set) - len(remaining)} of {len(missing_set)}")
                if remaining:
                    st.warning("The available Coursera catalog did not provide a selected course for these listed gaps: " + ", ".join(sorted(remaining)))
                else:
                    st.success("The selected courses cover all listed skill gaps in this dataset.")
            else:
                st.warning("No course in the available catalog had a direct skill-list overlap with this occupation's gaps. The semantic course suggestions are still available in Career Overview.")

    with export_tab:
        st.subheader("Download your career analysis")
        report_lines = ["AI Career Navigator - Career Analysis", "", "Recommended occupations:"]
        export_rows = []
        for item in results:
            report_lines += [
                f"{item['rank']}. {item['title']} (O*NET {item['soc']})",
                f"Job Zone: {item['zone']}",
                f"Listed-skill coverage: {item['skill_coverage']:.1%}",
                "Matched skills: " + ", ".join(item["matched"]),
                "Potential skill gaps: " + ", ".join(item["missing"]), ""
            ]
            export_rows.append({
                "rank": item["rank"], "occupation": item["title"], "onet_soc": item["soc"],
                "job_zone": item["zone"], "bi_encoder_similarity": item["bi_score"],
                "cross_encoder_score": item["rerank_score"], "listed_skill_coverage": item["skill_coverage"],
                "matched_skills": "; ".join(item["matched"]), "missing_skills": "; ".join(item["missing"])
            })
        report_lines += ["", "Note: Scores are ranking/overlap signals, not hiring probabilities."]
        st.download_button("Download text report", "\n".join(report_lines), file_name="career_navigator_report.txt", mime="text/plain")
        csv_bytes = pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8-sig")
        st.download_button("Download occupation comparison (CSV)", csv_bytes, file_name="career_occupation_comparison.csv", mime="text/csv")

st.divider()
st.caption("AI Career Navigator | O*NET + Coursera | Recommendations are informational and should be reviewed by the user.")
