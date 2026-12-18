"""Local RAG index: one citable chunk per authored troubleshooting step."""
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


class Knowledge:
    def __init__(self, directory="knowledge"):
        self.articles, self.chunks, documents = {}, [], []
        for path in sorted(Path(directory).glob("*.json")):
            for article in json.loads(path.read_text()):
                key = article["id"]
                if key in self.articles or not article["steps"]:
                    raise ValueError(f"Invalid or duplicate article: {key}")
                self.articles[key] = article
                for i, passage in enumerate(article["steps"]):
                    chunk = dict(issue=key, index=i, title=article["title"], passage=passage.strip(),
                                 ref=f"{path.name}#{key}/{i+1}")
                    self.chunks.append(chunk)
                    documents.append(" ".join([article["title"], *article["queries"], passage]))
        if not documents:
            raise ValueError("The knowledge directory contains no articles.")
        self.encoder = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.embeddings = self.encoder.fit_transform(documents)
        aliases = [(key, q) for key, article in self.articles.items() for q in article["queries"]]
        self.alias_keys = [key for key, _ in aliases]
        self.alias_vectors = self.encoder.transform([q for _, q in aliases])

    def search(self, query):
        embedding = self.encoder.transform([query])
        scores = linear_kernel(embedding, self.embeddings)[0]
        # Cosine alone discards unknown words: a single known word in an
        # unrelated question should not make an unsupported answer reliable.
        words = set(re.findall(r"[a-z]{2,}", query.lower())) - ENGLISH_STOP_WORDS
        coverage = sum(w in self.encoder.vocabulary_ for w in words)/max(1, len(words))
        best = {}
        for chunk, score in zip(self.chunks, scores):
            key = chunk["issue"]
            best[key] = max(best.get(key, 0.), float(score))
        for key, score in zip(self.alias_keys, linear_kernel(embedding, self.alias_vectors)[0]):
            best[key] = max(best[key], float(score)*.8)
        ranked = sorted(best, key=best.get, reverse=True)
        top = ranked[0]
        scope = self.articles[top].get("scope")
        if scope and not re.search(scope, query, re.I):
            return None
        margin = best[top] - (best[ranked[1]] if len(ranked)>1 else 0.)
        if best[top] < .14 or margin < .025 or coverage < .40:
            return None
        return top

    def lookup(self, issue, index):
        return next((c for c in self.chunks if c["issue"] == issue and c["index"] == index), None)
