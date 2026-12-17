"""Light retrieval-augmented generation (RAG) with TF-IDF. No vector database.

1. Split every markdown note in knowledge/ into paragraphs ("chunks").
2. Turn each chunk into a TF-IDF vector (word counts, down-weighting common words).
3. For a question, compute cosine similarity to every chunk and return the top 3.
"""
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KNOWLEDGE_DIR = Path(__file__).resolve().parent.parent / "knowledge"


def load_chunks(folder=KNOWLEDGE_DIR):
    """Return a list of {file, title, text} - one per paragraph of every note."""
    chunks = []
    for path in sorted(Path(folder).glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().split("\n")
        title = lines[0].lstrip("# ").strip()
        for para in "\n".join(lines[1:]).split("\n\n"):
            if para.strip():
                chunks.append({"file": path.name, "title": title, "text": para.strip()})
    return chunks


@lru_cache(maxsize=4)
def _index(folder=KNOWLEDGE_DIR):
    chunks = load_chunks(folder)
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    # Prefix the title so "sag" in the title helps every paragraph of sag.md.
    matrix = vectorizer.fit_transform([f"{c['title']} {c['text']}" for c in chunks])
    return chunks, vectorizer, matrix


def search_notes(query, k=3, folder=KNOWLEDGE_DIR):
    """Top-k note snippets for a free-text query, each with its file name and score."""
    chunks, vectorizer, matrix = _index(folder)
    scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
    best = scores.argsort()[::-1][:k]
    return [{"file": chunks[i]["file"], "title": chunks[i]["title"],
             "snippet": chunks[i]["text"], "score": round(float(scores[i]), 3)}
            for i in best if scores[i] > 0]
