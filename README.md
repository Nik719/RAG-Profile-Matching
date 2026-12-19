# RAG_Profile_Matching

An LLM-powered resume-to-job matching system built using Retrieval-Augmented Generation (RAG). It chunks resumes by section, embeds them with Cohere, stores them in ChromaDB, and matches them against job descriptions using hybrid (semantic + keyword) search.

Built as an extension of a Milestone 1 file-system assistant project (LLM tool-calling over local files).

## Features

- **Document processing**: Loads resumes, chunks them by section (Name, Contact, Summary, Skills, Experience, Education) instead of treating them as one blob
- **Metadata extraction**: Pulls structured fields (name, skills, years of experience, education) from each resume
- **Vector search**: Embeds each section with Cohere (`embed-english-v3.0`) and stores it in a persistent ChromaDB collection
- **Hybrid job matching**: Combines semantic similarity with keyword matching on must-have skills, plus a hard filter on minimum years of experience
- **Scored, explainable output**: Every match includes a 0–100 score, matched skills, relevant excerpts, and a plain-language reasoning string

## Project Structure

```
RAG_Profile_Matching/
├── file_assistant/
│   ├── fs_tools.py            # File read/list/write/search utilities
│   └── llm_file_assistant.py  # Milestone 1 tool-calling assistant
├── generate_dataset.py        # Generates synthetic resumes + JDs via LLM
├── resumes/                   # Generated resume .txt files
├── job_descriptions/          # Generated job description .txt files
├── resume_rag.py               # Part A: chunking, metadata, embeddings, ChromaDB storage
├── job_matcher.py               # Part B: hybrid search, scoring, ranking
├── ask.py                     # Interactive prompt for matching
├── run.bat                    # Windows shortcut for ask.py
├── ground_truth.json          # Relevant resumes per job, for accuracy metrics
├── notebook.ipynb                # Experimentation, metrics, analysis
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Copy the lines from `.env.example` into `.env` and fill in your keys (environment variables also work):
   ```
   COHERE_API_KEY=your-key-here
   OPENROUTER_API_KEY=your-key-here
   ```

## Usage

1. **Generate the dataset** (synthetic resumes + job descriptions):
   ```bash
   python3 generate_dataset.py
   ```

2. **Build the vector index** from the .txt, .pdf and .docx resumes (safe to re-run after changes):
   ```bash
   python3 resume_rag.py
   ```

3. **Match resumes to a job description**:
   ```bash
   python3 job_matcher.py
   ```
   Or import and call directly:
   ```python
   from job_matcher import match_resumes_to_job
   result = match_resumes_to_job("job_descriptions/jd_01.txt", top_k=10)
   ```

4. **Type your own prompt** and see the top 5 matches (on Windows, `.\run` does the same):
   ```bash
   python ask.py
   ```

5. **Run the notebook** (`notebook.ipynb`) for a full walkthrough, experiments, and performance metrics.

## Output Format

```json
{
  "job_description": "...",
  "top_matches": [
    {
      "candidate_name": "Jane Doe",
      "resume_path": "resumes/resume_01.txt",
      "match_score": 81,
      "matched_skills": ["Python", "SQL", "AWS"],
      "relevant_excerpts": ["..."],
      "reasoning": "Matched on SUMMARY, EXPERIENCE, and SKILLS sections with a score of 81/100. Key matching skills: Python, SQL, AWS."
    }
  ]
}
```

## How Matching Works

1. The job description is embedded and used to query ChromaDB for the most similar resume sections
2. Results are grouped by resume (best-matching section per candidate), not left as raw chunks
3. Candidates below the job's minimum-years requirement, or with none of the must-have skills, are filtered out
4. Each remaining candidate gets a blended score: 60% semantic similarity + 40% keyword overlap on must-have skills
5. Candidates are ranked by final score, with reasoning and excerpts attached

## Performance

`notebook.ipynb` measures latency, recall@5, recall@10, precision@5 and MRR against the labels in `ground_truth.json`, plus must-have skill coverage. Results on 34 resumes / 209 chunks and 6 job descriptions:

| Ranking | Recall@5 | Recall@10 | Precision@5 | MRR |
|---|---|---|---|---|
| Semantic only | 0.811 | 1.000 | 0.533 | 1.000 |
| Hybrid | 0.822 | 1.000 | 0.567 | 0.875 |

- **Average latency**: 0.39s per query (0.37s to 0.41s)
- **Must-have skill coverage**: 53.5% in top-10 matches

## Known Limitations

- Retrieval accuracy is measured against a small set of labels made by one reviewer (`ground_truth.json`), so it is indicative only
- Keyword matching looks for whole terms only, so related names are not credited (e.g. "PostgreSQL" does not count as "SQL")
- The 60/40 semantic/keyword weighting is a reasonable default, not tuned against a validation set
- Dataset is LLM-generated (synthetic), so it may not fully reflect real-world resume formatting and noise

## Tech Stack

- **LLM**: OpenRouter (`openrouter/free`) — dataset generation
- **Embeddings**: Cohere `embed-english-v3.0`
- **Vector DB**: ChromaDB (persistent, local)
- **Language**: Python 3
