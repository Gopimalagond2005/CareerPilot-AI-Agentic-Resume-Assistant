import json
import re
import streamlit as st
from pypdf import PdfReader
from google import genai
from google.genai import types

st.set_page_config(page_title="CareerPilot AI", page_icon="🚀", layout="wide")

SKILLS = [
    "python", "java", "sql", "machine learning", "deep learning", "generative ai",
    "agentic ai", "llm", "rag", "langchain", "langgraph", "prompt engineering",
    "pandas", "numpy", "scikit-learn", "tensorflow", "pytorch", "nlp",
    "computer vision", "docker", "git", "github", "aws", "azure", "api",
    "fastapi", "flask", "streamlit", "data analysis", "statistics", "linux",
    "communication", "problem solving", "postgresql", "mongodb"
]

def extract_pdf_text(uploaded_file):
    reader = PdfReader(uploaded_file)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()

def detect_skills(text):
    lower = text.lower()
    return sorted({skill for skill in SKILLS if re.search(r"(?<!\w)" + re.escape(skill) + r"(?!\w)", lower)})

def calculate_match(resume_skills, job_skills):
    """A deterministic Python tool used by the workflow to compare skill sets."""
    if not job_skills:
        return {"score": 0, "matched": [], "missing": []}
    matched = sorted(set(resume_skills) & set(job_skills))
    missing = sorted(set(job_skills) - set(resume_skills))
    score = round(100 * len(matched) / len(set(job_skills)))
    return {"score": score, "matched": matched, "missing": missing}

def ask_gemini(client, model, prompt):
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3)
    )
    return response.text or "The model returned an empty response."

def run_careerpilot(resume_text, job_text, api_key, model):
    client = genai.Client(api_key=api_key)

    # Agent 1: extracts a structured candidate profile.
    profile_prompt = f"""
You are the Resume Analyst agent. Read the resume and return ONLY valid JSON:
{{"summary":"2 sentence factual summary","skills":["skill 1","skill 2"],"projects":["project 1"],"experience_level":"entry-level/internship/experienced"}}
Do not invent qualifications. If information is absent, use an empty list or say not specified.
RESUME:
{resume_text[:14000]}
"""
    profile_raw = ask_gemini(client, model, profile_prompt)
    try:
        profile = json.loads(re.search(r"\{.*\}", profile_raw, re.S).group())
    except Exception:
        profile = {"summary": profile_raw, "skills": detect_skills(resume_text),
                   "projects": [], "experience_level": "Not determined"}

    # Agent 2: analyzes the job requirements.
    job_prompt = f"""
You are the Job Requirement Analyst agent. Analyze this job description.
Return ONLY valid JSON:
{{"role":"job title","must_have_skills":["skill"],"nice_to_have_skills":["skill"],"responsibilities":["responsibility"]}}
Do not add requirements that are not reasonably supported by the job description.
JOB DESCRIPTION:
{job_text[:10000]}
"""
    job_raw = ask_gemini(client, model, job_prompt)
    try:
        job = json.loads(re.search(r"\{.*\}", job_raw, re.S).group())
    except Exception:
        job = {"role": "Target role", "must_have_skills": detect_skills(job_text),
               "nice_to_have_skills": [], "responsibilities": []}

    # Python tool: compares skills without asking the LLM to invent a score.
    resume_skills = set(s.lower() for s in profile.get("skills", [])) | set(detect_skills(resume_text))
    required = set(s.lower() for s in job.get("must_have_skills", [])) | set(detect_skills(job_text))
    match = calculate_match(resume_skills, required)

    # Agent 3: turns the analysis and tool output into an actionable plan.
    coach_prompt = f"""
You are the Career Coach agent. Use ONLY the supplied evidence.
Candidate profile: {json.dumps(profile, ensure_ascii=False)}
Job analysis: {json.dumps(job, ensure_ascii=False)}
Deterministic skill comparison: {json.dumps(match, ensure_ascii=False)}
Create a useful report with these headings:
1. Candidate snapshot
2. Strengths relevant to this role
3. Skill gaps (prioritize the top 5; distinguish confirmed gaps from uncertain ones)
4. A realistic 14-day learning plan (daily tasks and a small deliverable)
5. Five likely interview questions with short guidance on what a good answer should cover
6. Resume improvement suggestions (do not fabricate experience, metrics or skills)
Be specific, concise, encouraging and honest. Explain that the score is a keyword-based estimate, not a hiring probability.
"""
    report = ask_gemini(client, model, coach_prompt)
    return profile, job, match, report

st.title("🚀 CareerPilot AI")
st.subheader("Your Agentic AI Resume & Job Preparation Assistant")
st.caption("Upload a resume, add a job description, and run a multi-step AI analysis workflow.")

with st.sidebar:
    st.header("⚙️ Configuration")
    api_key = st.text_input("Gemini API key", type="password",
                            help="Create a key in Google AI Studio. Never commit it to GitHub.")
    model = st.text_input("Gemini model ID", value="gemini-2.5-flash")
    st.info("Your resume text is sent to the Gemini API when you click Analyze. Use a test/resume copy and avoid sensitive personal information.")

left, right = st.columns(2)
with left:
    st.markdown("### 1. Upload your resume")
    resume_file = st.file_uploader("Choose a PDF resume", type=["pdf"])
with right:
    st.markdown("### 2. Add a job description")
    job_text = st.text_area("Paste the complete job description", height=230,
                            placeholder="Paste the job title, responsibilities and required skills...")

if st.button("✨ Analyze my career fit", type="primary", use_container_width=True):
    if not api_key:
        st.error("Enter your Gemini API key in the sidebar.")
    elif not resume_file:
        st.error("Upload a PDF resume.")
    elif not job_text.strip():
        st.error("Paste a job description.")
    else:
        try:
            with st.spinner("Agents are analyzing your resume, job requirements and skill gaps..."):
                resume_text = extract_pdf_text(resume_file)
                if len(resume_text) < 50:
                    st.error("Could not extract enough text. Try a text-based PDF rather than a scanned image.")
                    st.stop()
                profile, job, match, report = run_careerpilot(resume_text, job_text, api_key, model)

            st.success("Analysis completed.")
            st.markdown("## Your results")
            a, b, c = st.columns(3)
            a.metric("Keyword skill match", f"{match['score']}%")
            b.metric("Matched skills", len(match["matched"]))
            c.metric("Potential gaps", len(match["missing"]))
            st.caption("This is a simple keyword overlap estimate, not a prediction of interview or hiring success.")

            tab1, tab2, tab3 = st.tabs(["📊 Match analysis", "🧠 AI preparation report", "🔎 Extracted profile"])
            with tab1:
                st.markdown("**Matched skills**")
                st.write(", ".join(match["matched"]) if match["matched"] else "No direct keyword matches detected.")
                st.markdown("**Potential missing skills**")
                st.write(", ".join(match["missing"]) if match["missing"] else "No missing keywords detected.")
                st.markdown("**Target role**")
                st.write(job.get("role", "Not identified"))
            with tab2:
                st.markdown(report)
                st.download_button("⬇️ Download preparation report",
                                   data=report, file_name="careerpilot_preparation_report.md",
                                   mime="text/markdown")
            with tab3:
                st.json(profile)
                st.markdown("**Job requirements extracted**")
                st.json(job)
        except Exception as exc:
            st.error(f"Something went wrong: {exc}")
            st.info("Check your API key, model ID, internet connection and PDF format.")

st.divider()
st.caption("CareerPilot AI | Educational prototype. Verify all AI-generated advice before using it.")
