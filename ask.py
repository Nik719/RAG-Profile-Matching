"""Type what you are looking for and see the best matching resumes."""
import re

from job_matcher import has_skill, match_resumes_to_text
from resume_rag import collection

# Words found in skill lists that describe a role or level rather than a skill
NOT_SKILLS = {
    "advanced", "api", "backend", "basic", "communication", "database", "frontend", "functions",
    "mobile", "monitoring", "network", "reporting", "tools", "web", "working",
}
# Skills that are also everyday words, so they only count when capitalised
CAPITALISED_ONLY = {"Boost", "Combine", "Express", "Glue", "Go", "Helm", "Room", "Swift"}


def known_skills():
    """Every skill listed in the indexed resumes."""
    skills = {}
    for metadata in collection.get(include=["metadatas"])["metadatas"]:
        # drop group labels such as "Frontend:" so they are not treated as skills
        listed = re.sub(r"(?m)(^|;)[^:;,\n]*:", ";", metadata["skills"])
        for skill in re.split(r"[,;:()\n]", listed):
            skill = skill.strip(" -\u2022.")
            if len(skill) > 1 and skill.lower() not in NOT_SKILLS:
                skills.setdefault(skill.lower(), skill)
    return list(skills.values())


def skills_in_prompt(prompt, skills):
    """Known skills named in the prompt. 'REST' is dropped if 'REST APIs' is also found."""
    found = [s for s in skills if has_skill(s, prompt)
             and (s not in CAPITALISED_ONLY or re.search(rf"\b{s}\b", prompt))]
    return [s for s in found if not any(s != other and has_skill(s, other) for other in found)]


def main():
    if collection.count() == 0:
        raise SystemExit("The resume index is empty. Run resume_rag.py first.")
    skills = known_skills()
    print("Describe who you are looking for, e.g. Python developer with AWS and 5+ years experience")
    print("Type exit to stop.")

    while True:
        try:
            prompt = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if prompt.lower() in ("exit", "quit"):
            break
        if not prompt:
            continue

        must_have = skills_in_prompt(prompt, skills)
        print("Skills looked for:", ", ".join(must_have) or "none recognised, ranking by meaning only")
        matches = match_resumes_to_text(prompt, must_have, top_k=5)["top_matches"]
        if not matches:
            print("No matching resumes found.")
        for rank, match in enumerate(matches, start=1):
            print(f"\n{rank}. {match['candidate_name']} - {match['match_score']}/100 ({match['resume_path']})")
            print(f"   {match['reasoning']}")


if __name__ == "__main__":
    main()
