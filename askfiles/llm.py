"""Generate an answer with an LLM, or extract one when no API key is set."""

import json
import os
import re
import urllib.error
import urllib.request

from .config import API_URL, API_VERSION, DEFAULT_MODEL, TOP_K
from .loader import describe
from .semantic import dot, normalize, split_sentences
from .tokenizer import tokenize
from .utils import warn


def build_prompt(question, hits):
    context = "\n\n".join(
        f"[{i}] (source: {describe(chunk)})\n{chunk.text}" for i, (chunk, _) in enumerate(hits, start=1)
    )
    return (
        "You are a careful assistant. Answer the question using ONLY the context below.\n"
        "Cite the passages you used like [1] or [2]. "
        "If the answer is not in the context, say that you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )


def call_llm(prompt):
    """Call the Anthropic Messages API. Returns None if there is no key or the call fails."""
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return None
    body = json.dumps(
        {
            "model": os.environ.get("RAG_MODEL", DEFAULT_MODEL),
            "max_tokens": 500,
            "messages": [{"role": "user", "content": prompt}],
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "content-type": "application/json",
            "x-api-key": key,
            "anthropic-version": API_VERSION,
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.load(response)
        return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()
    except urllib.error.HTTPError as error:
        hints = {
            401: "the API key is invalid",
            403: "the API key is not allowed to use this model",
            404: "the model name is not valid; check the RAG_MODEL environment variable",
            429: "rate limit reached, try again later",
        }
        warn(f"LLM call failed (HTTP {error.code}: {hints.get(error.code, error.reason)}). "
             "Using the extractive answer instead.")
        return None
    except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as error:
        warn(f"LLM call failed ({error}). Using the extractive answer instead.")
        return None


# The bullet, number or heading mark at the start of a line.
LINE_MARKER = re.compile(r"^(#+|[-*•]|\d+[.)])\s+")


def opening_sentences(text, limit=300):
    """The first whole sentences of a passage, up to about `limit` characters.

    Used when no sentence shares a word with the question, which is normal when
    they are in different languages.
    """
    kept = ""
    for sentence in re.split(r"(?<=[.!?؟])\s+|\n+", text):
        if kept and len(kept) + len(sentence) >= limit:
            break
        kept = f"{kept} {sentence}".strip()
    return kept if len(kept) <= limit * 2 else kept[:limit].rsplit(" ", 1)[0] + "…"


def closest_in_meaning(question, hits, embed, n=3):
    """The sentences whose vectors are closest to the question's, in any language."""
    sentences = list(dict.fromkeys(
        LINE_MARKER.sub("", sentence.strip())
        for chunk, _ in hits for line in chunk.text.split("\n") for sentence in split_sentences(line)))
    query = normalize(embed([question])[0])
    scores = [dot(query, normalize(vector)) for vector in embed(sentences)]
    return [sentences[i] for i in sorted(range(len(sentences)), key=lambda i: -scores[i])[:n]]


def extractive_answer(question, hits, embed=None, n=2):
    """No-LLM fallback: return the sentences that share the most words with the question."""
    query_terms = set(tokenize(question))
    candidates = []
    for chunk, _ in hits:
        for sentence in re.split(r"(?<=[.!?؟])\s+|\n+", chunk.text):
            overlap = len(query_terms & set(tokenize(sentence)))
            if overlap:
                candidates.append((overlap, LINE_MARKER.sub("", sentence.strip())))
    # Neighbouring chunks overlap, so a sentence can come back twice or cut off.
    unique = []
    for overlap, sentence in candidates:
        core = sentence.rstrip(".!?؟")
        cut_off = any(core != other.rstrip(".!?؟") and core in other for _, other in candidates)
        if not cut_off and all(sentence != kept for _, kept in unique):
            unique.append((overlap, sentence))
    best = [sentence for _, sentence in sorted(unique, key=lambda c: -c[0])[:n]]
    if embed is None:
        return "\n".join(best) or opening_sentences(hits[0][0].text)
    # With an embedding model: the best sentence by words (if one shares a word),
    # then the best by meaning. Words alone cannot cross languages.
    picked = best[:1] + closest_in_meaning(question, hits, embed)
    return "\n".join(list(dict.fromkeys(picked))[:n])


def not_found_message(question):
    """Reply in Arabic to an Arabic question."""
    if re.search(r"[\u0600-\u06ff]", question):
        return "لم أجد ما يجيب عن سؤالك في ملفاتك."
    return "I couldn't find anything relevant in your documents."


def cited_numbers(answer):
    """The passage numbers an answer cites, such as [1] or [1, 3]."""
    numbers = set()
    for group in re.findall(r"\[([\d\s,،\-–]+)\]", answer):
        for first, last in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", group):
            numbers.update(range(int(first), min(int(last or first), 1000) + 1))
    return numbers


def sources_in_answer(answer, hits):
    """The numbers of the passages that contain a line of an extractive answer."""
    lines = [" ".join(line.rstrip("…").split()) for line in answer.split("\n")]
    used = set()
    for number, (chunk, _) in enumerate(hits, start=1):
        text = " ".join(chunk.text.split())
        if any(line and line in text for line in lines):
            used.add(number)
    return used


def answer_question(question, index, k=TOP_K):
    """Run retrieval + generation. Returns a dict with the answer, the mode and the sources."""
    hits = index.search(question, k)
    # Only some indexes (the re-ranker) can judge whether their hits are good enough.
    has_evidence = getattr(index, "has_evidence", None)
    if not hits or (has_evidence is not None and not has_evidence(hits)):
        return {"answer": not_found_message(question), "mode": "none", "sources": []}

    llm_answer = call_llm(build_prompt(question, hits))
    mode = "llm" if llm_answer else "extractive"
    answer = llm_answer or extractive_answer(question, hits, getattr(index, "embed", None))
    sources = [
        {"number": number, "source": c.source, "page": c.page, "chunk": c.position, "score": round(s, 2)}
        for number, (c, s) in enumerate(hits, start=1)
    ]
    # List only what the answer used: "I don't know" must not come with sources,
    # and neither must a passage that gave no sentence to an extractive answer.
    used = cited_numbers(llm_answer) if llm_answer else sources_in_answer(answer, hits)
    sources = [source for source in sources if source["number"] in used]
    return {"answer": answer, "mode": mode, "sources": sources}
