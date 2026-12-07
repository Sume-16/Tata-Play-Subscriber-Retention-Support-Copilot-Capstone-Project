# policy_rag.py - Part D, Task 4: retrieval-augmented policy assistant
import os
import re
import chromadb
import pandas as pd
from chromadb.utils import embedding_functions
import mock_llm
from llm_client import call_llm, reset_stats

POLICY_DIR = "data/policies"
FALLBACK = "I don't have enough information to answer that."
GROUNDED = ("POLICY ASSISTANT. You answer questions about Tata Play policies. "
            "Answer using only the context below. If the answer is not in the context, "
            "say that you do not have enough information.")
UNGROUNDED = "POLICY ASSISTANT. Answer the question."
THRESHOLD = 0.32      

client = chromadb.Client()
embedder = embedding_functions.ONNXMiniLM_L6_V2()
def chunk_text(text, size=400, overlap=60):
    """Split text into chunks of `size` characters that start every size - overlap characters."""
    chunks, start = [], 0
    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def build_collection(size=400, overlap=60):
    """Chunk the five policy files and store them in an in-memory Chroma collection (cosine distance)."""
    collection = client.create_collection(name=f"policies_{size}_{overlap}", embedding_function=embedder,
                                          metadata={"hnsw:space": "cosine"})
    for file in sorted(os.listdir(POLICY_DIR)):
        text = open(os.path.join(POLICY_DIR, file), encoding="utf-8").read()
        chunks = chunk_text(text, size, overlap)
        collection.add(ids=[f"{file}#{i}" for i in range(len(chunks))], documents=chunks,
                       metadatas=[{"source": file, "chunk": i} for i in range(len(chunks))])
    return collection
store = build_collection()


def retrieve(query, k=3, collection=None):
    """Return the k most similar chunks as dicts with source, similarity (1 - cosine distance) and text."""
    result = (collection or store).query(query_texts=[query], n_results=k)
    return [{"source": meta["source"], "similarity": 1 - dist, "text": text}
            for meta, dist, text in zip(result["metadatas"][0], result["distances"][0], result["documents"][0])]

def answer(question, collection=None, threshold=THRESHOLD, grounded=True):
    """Answer a policy question from the top-3 chunks; below the threshold return the fallback without calling the model."""
    hits = retrieve(question, 3, collection)
    sources = [hit["source"] for hit in hits]
    if not grounded:
        return call_llm([{"role": "system", "content": UNGROUNDED},
                         {"role": "user", "content": question}]), sources
    if hits[0]["similarity"] < threshold:
        return FALLBACK, sources
    context = "\n\n".join(f"[{hit['source']}]\n{hit['text']}" for hit in hits)
    messages = [{"role": "system", "content": GROUNDED},
                {"role": "user", "content": f"CONTEXT:\n{context}\nQUESTION:\n{question}"}]
    return call_llm(messages), sources

def has_fact(text, fact):
    """True when the expected fact appears in the text (line breaks ignored)."""
    return fact in " ".join(str(text).split())

def keyword_words(text):
    """Lower-case words without the mock's stop words."""
    return set(re.findall(r"[a-z]+", text.lower())) - mock_llm.STOP

def keyword_top1(question, policy_words):
    """Keyword baseline: the file sharing the most words with the question (ties go to the alphabetically first file)."""
    best_file, best_count = None, -1
    for file in sorted(policy_words):
        count = len(policy_words[file] & keyword_words(question))
        if count > best_count:
            best_file, best_count = file, count
    return best_file

if __name__ == "__main__":
    lines = []

    def log(text=""):
        """Print a line and keep it for outputs/policy_rag_output.txt."""
        print(text)
        lines.append(str(text))

    # Task 4a: chunks per file
    log("TASK 4a - Chunks (size 400, overlap 60)")
    for file in sorted(os.listdir(POLICY_DIR)):
        text = open(os.path.join(POLICY_DIR, file), encoding="utf-8").read()
        log(f"  {file}: {len(chunk_text(text))}")
    log(f"Total chunks in the collection: {store.count()}")

    # Task 4c: retrieval evaluation
    log("\nTASK 4c - Retrieval evaluation")
    evals = pd.read_csv("data/raw/policy_eval.csv")
    answerable = evals["expected_file"].notna()
    policy_words = {file: keyword_words(open(os.path.join(POLICY_DIR, file), encoding="utf-8").read())
                    for file in sorted(os.listdir(POLICY_DIR))}

    top1, sims, hit3, keyword_pick = [], [], [], []
    for row in evals.itertuples():
        hits = retrieve(row.question)
        top1.append(hits[0]["source"])
        sims.append(round(hits[0]["similarity"], 3))
        hit3.append(row.expected_file in [hit["source"] for hit in hits] if answerable[row.Index] else None)
        keyword_pick.append(keyword_top1(row.question, policy_words))
    evals["top1_source"], evals["top1_similarity"], evals["hit_at_3"] = top1, sims, hit3

    ans = evals[answerable]
    log(f"Correct file in top 3: {ans['hit_at_3'].sum()} of {len(ans)}")
    log(f"Correct top-1 file:    {(ans['top1_source'] == ans['expected_file']).sum()} of {len(ans)}")
    log(f"Top-1 similarity, answerable:   {ans['top1_similarity'].min():.3f} to {ans['top1_similarity'].max():.3f} "
        f"(mean {ans['top1_similarity'].mean():.3f})")
    log(f"Top-1 similarity, unanswerable: {list(evals.loc[~answerable, 'top1_similarity'])}")
    keyword_right = sum(p == f for p, f, a in zip(keyword_pick, evals["expected_file"], answerable) if a)
    log(f"Keyword baseline top-1 correct: {keyword_right} of {len(ans)}")

    # Task 4d: calibrate the threshold, then answer with and without grounding
    low_ans = ans["top1_similarity"].min()
    high_unans = evals.loc[~answerable, "top1_similarity"].max()
    THRESHOLD = round((low_ans + high_unans) / 2, 3)
    log(f"\nTASK 4d - Threshold = midpoint of {low_ans:.3f} and {high_unans:.3f} = {THRESHOLD} "
        f"(margin window {low_ans - high_unans:.3f})")

    mock_llm.reset()
    reset_stats()
    evals["grounded_answer"] = [answer(q, threshold=THRESHOLD)[0] for q in evals["question"]]
    mock_llm.reset()
    evals["ungrounded_answer"] = [answer(q, grounded=False)[0] for q in evals["question"]]

    fact_ok = [has_fact(a, f) for a, f in zip(evals.loc[answerable, "grounded_answer"], ans["expected_fact"])]
    in_top3_400 = [has_fact(" ".join(hit["text"] for hit in retrieve(q)), f)
                   for q, f in zip(ans["question"], ans["expected_fact"])]
    log(f"Grounded answers with the expected fact: {sum(fact_ok)} of {len(ans)}")
    log(f"Unanswerable questions given the fallback: {(evals.loc[~answerable, 'grounded_answer'] == FALLBACK).sum()} of {(~answerable).sum()}")
    log(f"Distinct ungrounded answers: {evals['ungrounded_answer'].nunique()} -> {evals['ungrounded_answer'].iloc[0]}")
    for row in evals.itertuples():
        log(f"  [{row.top1_similarity:.3f} {row.top1_source}] {row.question}\n      -> {' '.join(row.grounded_answer.split())}")

    evals[["question", "expected_file", "top1_source", "top1_similarity", "hit_at_3",
           "grounded_answer", "ungrounded_answer"]].to_csv("outputs/rag_eval.csv", index=False)
    log("outputs/rag_eval.csv: 16 rows")

    # Task 4e: smaller chunks
    log("\nTASK 4e - Chunk size 200, overlap 30")
    small = build_collection(200, 30)
    in_top3 = [has_fact(" ".join(hit["text"] for hit in retrieve(q, 3, small)), f)
               for q, f in zip(ans["question"], ans["expected_fact"])]
    mock_llm.reset()
    small_answers = [answer(q, small, THRESHOLD)[0] for q in ans["question"]]
    small_ok = [has_fact(a, f) for a, f in zip(small_answers, ans["expected_fact"])]
    log(f"Chunks: {small.count()} (400/60: {store.count()})")
    log(f"Expected fact in top-3 chunks: {sum(in_top3)} of 12 (400/60: {sum(in_top3_400)} of 12)")
    log(f"Grounded answers with the fact: {sum(small_ok)} of 12 (400/60: {sum(fact_ok)} of 12)")
    for q, ok, a in zip(ans["question"], small_ok, small_answers):
        if not ok:
            log(f"  missed: {q}\n      -> {' '.join(a.split())}")

    with open("outputs/policy_rag_output.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")