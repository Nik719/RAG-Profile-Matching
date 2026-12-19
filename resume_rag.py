import os
import re
import cohere
import chromadb
from dotenv import load_dotenv
from file_assistant.fs_tools import read_file, list_files

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

_cohere_client = None
chroma_client = chromadb.PersistentClient(path="chroma_db")
collection = chroma_client.get_or_create_collection(name="resumes")

# Headings as they appear in resumes (compared in upper case) -> section name
SECTION_ALIASES = {
    "NAME": "NAME",
    "CONTACT": "CONTACT",
    "CONTACT INFORMATION": "CONTACT",
    "SUMMARY": "SUMMARY",
    "PROFESSIONAL SUMMARY": "SUMMARY",
    "PROFILE": "SUMMARY",
    "SKILLS": "SKILLS",
    "TECHNICAL SKILLS": "SKILLS",
    "EXPERIENCE": "EXPERIENCE",
    "WORK EXPERIENCE": "EXPERIENCE",
    "PROFESSIONAL EXPERIENCE": "EXPERIENCE",
    "EDUCATION": "EDUCATION",
    "PROJECTS": "PROJECTS",
    "CERTIFICATIONS": "CERTIFICATIONS",
    "CERTIFICATIONS & ACHIEVEMENTS": "CERTIFICATIONS",
    "ADDITIONAL INFORMATION": "ADDITIONAL",
}

NUMBER_WORDS = {
    word: number for number, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split(), start=1)
}
YEARS_PATTERN = re.compile(r"\b(\d+|" + "|".join(NUMBER_WORDS) + r")\+?[\s-]+years?\b", re.IGNORECASE)


def get_cohere_client():
    """Created on first use, so parsing and tests work without an API key."""
    global _cohere_client
    if _cohere_client is None:
        api_key = os.environ.get("COHERE_API_KEY")
        if not api_key:
            raise RuntimeError("COHERE_API_KEY is not set. Add it to .env or your environment variables.")
        _cohere_client = cohere.Client(api_key)
    return _cohere_client


def chunk_resume(text):
    """
    Splits resume text into a dict like:
    {"NAME": "...", "CONTACT": "...", "SUMMARY": "...", ...}
    Lines above the first heading are read as the name, then contact details.
    Returns {} if the text has no recognisable headings.
    """
    chunks = {}
    preamble = []
    current_section = None

    for line in text.split("\n"):
        heading = SECTION_ALIASES.get(line.strip().rstrip(":").upper())
        if heading:
            current_section = heading
            chunks.setdefault(heading, [])
        elif current_section:
            chunks[current_section].append(line)
        elif line.strip():
            preamble.append(line.strip())

    chunks = {section: "\n".join(lines).strip() for section, lines in chunks.items()}

    if chunks and preamble:
        if not chunks.get("NAME"):
            chunks["NAME"] = preamble.pop(0)
        if preamble and not chunks.get("CONTACT"):
            chunks["CONTACT"] = "\n".join(preamble)

    return chunks

def parse_years(text):
    """
    Finds the first '3 years', '5+ years' or 'three years' in the text.
    Returns an integer, or 0 if not found.
    """
    match = YEARS_PATTERN.search(text)
    if not match:
        return 0
    value = match.group(1).lower()
    return int(value) if value.isdigit() else NUMBER_WORDS[value]


def extract_years_experience(chunks):
    """Years stated in the SUMMARY section (0 if fresh graduate / not mentioned)."""
    return parse_years(chunks.get("SUMMARY", ""))


def extract_metadata(chunks):
    """
    Builds a clean metadata dict from chunked sections.
    """
    return {
        "name": chunks.get("NAME", "Unknown").strip(),
        "skills": chunks.get("SKILLS", "").strip(),
        "years_experience": extract_years_experience(chunks),
        "education": chunks.get("EDUCATION", "").strip(),
    }

def load_and_process_resumes(directory="resumes"):
    """
    Loads every .txt, .pdf and .docx resume in the directory, chunks it, and extracts metadata.
    Returns a list of dicts: [{"filepath":..., "chunks":..., "metadata":...}, ...]
    """
    list_result = list_files(directory)

    if not list_result["success"]:
        print(f"Error listing directory: {list_result['error']}")
        return []

    processed = []

    for file_info in list_result["files"]:
        filepath = os.path.join(directory, file_info["name"])
        if os.path.splitext(filepath)[1].lower() not in (".txt", ".pdf", ".docx"):
            continue

        result = read_file(filepath)
        if not result["success"]:
            print(f"Skipping {filepath}: {result['error']}")
            continue

        chunks = chunk_resume(result["content"])
        if not chunks:
            print(f"Skipping {filepath}: no resume sections found")
            continue
        metadata = extract_metadata(chunks)

        processed.append({
            "filepath": filepath,
            "chunks": chunks,
            "metadata": metadata
        })

    return processed

def embed_texts(texts):
    """
    Takes a list of strings, returns a list of embedding vectors (one per string).
    """
    response = get_cohere_client().embed(
        texts=texts,
        model="embed-english-v3.0",
        input_type="search_document"
    )
    return response.embeddings


def store_resumes_in_chromadb(processed_resumes):
    """
    For every resume's chunks, embed each section and store it in ChromaDB
    with metadata so we can filter/trace results later. Safe to re-run: existing
    chunks are updated and chunks no longer in the resumes are removed.
    """
    ids = []
    documents = []
    metadatas = []

    for resume in processed_resumes:
        filepath = resume["filepath"]
        chunks = resume["chunks"]
        metadata = resume["metadata"]

        for section_name, section_text in chunks.items():
            if not section_text:
                continue  # skip empty sections

            chunk_id = f"{filepath}::{section_name}"
            ids.append(chunk_id)
            documents.append(section_text)
            metadatas.append({
                "filepath": filepath,
                "section": section_name,
                "name": metadata["name"],
                "skills": metadata["skills"],
                "years_experience": metadata["years_experience"],
                "education": metadata["education"],
            })

    if not documents:
        print("No resumes to store.")
        return

    print(f"Embedding {len(documents)} chunks...")
    embeddings = embed_texts(documents)

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )
    stale = set(collection.get(include=[])["ids"]) - set(ids)
    if stale:
        collection.delete(ids=list(stale))
    print(f"Stored {len(documents)} chunks in ChromaDB.")

def test_query(query_text, n_results=3):
    """
    Quick sanity check: embed a query and see what comes back.
    """
    query_embedding = get_cohere_client().embed(
        texts=[query_text],
        model="embed-english-v3.0",
        input_type="search_query"   # note: different input_type than storing documents
    ).embeddings[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    for i in range(len(results["ids"][0])):
        print(f"\n--- Match {i+1} ---")
        print("ID:", results["ids"][0][i])
        print("Distance:", results["distances"][0][i])
        print("Section:", results["metadatas"][0][i]["section"])
        print("Name:", results["metadatas"][0][i]["name"])
        print("Text snippet:", results["documents"][0][i][:150])

if __name__ == "__main__":
    all_resumes = load_and_process_resumes("resumes")
    store_resumes_in_chromadb(all_resumes)
    print("Total items in ChromaDB:", collection.count())
