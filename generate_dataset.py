import os
from dotenv import load_dotenv
from openai import OpenAI
from file_assistant.fs_tools import write_file

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

RESUME_HEADERS = ["NAME", "CONTACT", "SUMMARY", "SKILLS", "EXPERIENCE", "EDUCATION"]
JD_HEADERS = ["TITLE", "COMPANY", "REQUIRED_SKILLS", "EXPERIENCE_REQUIRED", "RESPONSIBILITIES", "QUALIFICATIONS"]

def get_client():
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set. Add it to .env or your environment variables.")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)

def call_llm(client, prompt):
    response = client.chat.completions.create(
        model="openrouter/free",
        messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

resume_profiles = [
    "3 years experience, Backend Developer, Python/Django, fintech company",
    "Fresh graduate, Frontend Developer, React/JavaScript, no professional experience",
    "8 years experience, Data Scientist, Python/ML/SQL, healthcare industry",
    "5 years experience, Full Stack Developer, MERN stack, e-commerce",
    "2 years experience, DevOps Engineer, AWS/Docker/Kubernetes, SaaS startup",
    "10 years experience, Engineering Manager, Java/Spring, banking sector",
    "1 year experience, QA Engineer, Selenium/Python, retail industry",
    "6 years experience, Mobile Developer, Android/Kotlin, edtech company",
    "4 years experience, Backend Developer, Node.js/Express, logistics",
    "Fresh graduate, Data Analyst, Excel/SQL/Power BI, no professional experience",
    "7 years experience, Machine Learning Engineer, Python/TensorFlow/PyTorch, healthtech",
    "3 years experience, Frontend Developer, Vue.js/TypeScript, media company",
    "9 years experience, Solutions Architect, AWS/Azure, consulting firm",
    "2 years experience, Backend Developer, Go/PostgreSQL, fintech startup",
    "5 years experience, Data Engineer, Spark/Airflow/Python, e-commerce",
    "Fresh graduate, Software Engineer, Java/C++, no professional experience",
    "6 years experience, iOS Developer, Swift/SwiftUI, travel industry",
    "4 years experience, Product Manager, Agile/Scrum, SaaS company",
    "8 years experience, Site Reliability Engineer, Kubernetes/Terraform, cloud provider",
    "1 year experience, Backend Developer, Python/Flask, healthtech startup",
    "3 years experience, Full Stack Developer, Django/React, government sector",
    "12 years experience, Principal Engineer, distributed systems/Java, telecom",
    "2 years experience, Data Scientist, Python/scikit-learn, insurance",
    "5 years experience, Cloud Engineer, GCP/Kubernetes, media streaming",
    "Fresh graduate, DevOps Engineer, Linux/Docker, no professional experience",
    "7 years experience, Backend Developer, Ruby on Rails, marketplace company",
    "3 years experience, Security Engineer, penetration testing/Python, banking",
    "6 years experience, Frontend Developer, Angular/TypeScript, enterprise software",
    "4 years experience, Data Analyst, Python/Tableau, retail chain",
    "9 years experience, Technical Lead, microservices/Java, e-commerce platform",
    "2 years experience, Full Stack Developer, Next.js/Node.js, edtech",
]
jd_profiles = [
    "Backend Developer, 5+ years Python required, fintech, must-have skills: Python, SQL, AWS",
    "Data Scientist, 3+ years required, healthcare industry, must-have skills: Python, Machine Learning, SQL",
    "Frontend Developer, 2+ years required, e-commerce, must-have skills: React, JavaScript, TypeScript",
    "DevOps Engineer, 4+ years required, cloud/SaaS, must-have skills: AWS, Kubernetes, Docker",
    "Full Stack Developer, 3+ years required, startup environment, must-have skills: Node.js, React, MongoDB",
    "Machine Learning Engineer, 5+ years required, healthtech, must-have skills: Python, TensorFlow, PyTorch",
]

def build_resume_prompt(profile):
    return f"""Write a realistic, plain-text resume for this profile: {profile}.
Invent a unique, realistic full name for this person. Do NOT use placeholder names like "John Doe" or "Jane Doe".
Format strictly as follows: each section header on its own line, IMMEDIATELY followed by that section's content (not all headers listed first). Use exactly these headers, in this order: NAME, CONTACT, SUMMARY, SKILLS, EXPERIENCE, EDUCATION.
Example structure:
NAME
<name here>
CONTACT
<contact info here>
SUMMARY
<summary here>
...and so on.

Keep it concise, realistic, no markdown formatting."""

def build_jd_prompt(profile):
    return f"""Write a realistic, plain-text job description for this profile: {profile}.
Use these exact section headers, each on its own line: TITLE, COMPANY, REQUIRED_SKILLS, EXPERIENCE_REQUIRED, RESPONSIBILITIES, QUALIFICATIONS.
Keep it concise, realistic, no markdown formatting."""

def has_headers(text, headers):
    """True if every header starts a line, so replies like 'User Safety: safe' are rejected."""
    lines = [line.strip() for line in (text or "").split("\n")]
    return all(any(line == h or line.startswith(h + ":") for line in lines) for h in headers)

def generate_file(client, filepath, prompt, headers, attempts=3):
    """Generate one file, retrying incomplete replies. An existing file is kept on failure."""
    for _ in range(attempts):
        text = call_llm(client, prompt)
        if has_headers(text, headers):
            result = write_file(filepath, text)
            if not result["success"]:
                print(f"Could not write {filepath}: {result['error']}")
            return result["success"]
    print(f"No usable reply for {filepath} after {attempts} attempts")
    return False

def generate_dataset():
    client = get_client()
    os.makedirs("resumes", exist_ok=True)
    os.makedirs("job_descriptions", exist_ok=True)

    for i, profile in enumerate(resume_profiles, start=1):
        prompt = build_resume_prompt(profile)
        if generate_file(client, f"resumes/resume_{i:02d}.txt", prompt, RESUME_HEADERS):
            print(f"Generated resume {i}/{len(resume_profiles)}")

    for i, profile in enumerate(jd_profiles, start=1):
        prompt = build_jd_prompt(profile)
        if generate_file(client, f"job_descriptions/jd_{i:02d}.txt", prompt, JD_HEADERS):
            print(f"Generated job description {i}/{len(jd_profiles)}")

if __name__ == "__main__":
    generate_dataset()
