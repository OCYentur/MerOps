"""A tiny keyword + IDF retrieval index over a folder of text files.

Deliberately dependency-free: the point is to show the retrieval path the
agent uses for internal knowledge, not to compete with a vector store.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+")

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "with", "as", "at", "by", "from", "how", "what", "which", "do", "does",
    "did", "can", "i", "you", "we", "me", "my", "our", "your", "me",
}


def tokenize(text: str) -> list[str]:
    tokens = TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for token in tokens:
        if token in STOPWORDS or len(token) < 2:
            continue
        if token.endswith("s") and len(token) > 3:
            token = token[:-1]
        out.append(token)
    return out


@dataclass
class Doc:
    path: Path
    title: str
    text: str
    tokens: Counter


class Corpus:
    """Search one or more directories of .md/.txt files."""

    SUFFIXES = {".md", ".txt", ".markdown"}

    def __init__(self, root: Path | list[Path]) -> None:
        roots = root if isinstance(root, (list, tuple)) else [root]
        self.roots = [Path(r).resolve() for r in roots]
        self.docs: list[Doc] = []
        self._df: Counter[str] = Counter()
        self._build()

    def _build(self) -> None:
        for root in self.roots:
            if not root.exists():
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or path.suffix.lower() not in self.SUFFIXES:
                    continue
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                tokens = Counter(tokenize(text))
                self.docs.append(
                    Doc(
                        path=path,
                        title=path.stem.replace("_", " ").replace("-", " "),
                        text=text,
                        tokens=tokens,
                    )
                )
                self._df.update(tokens.keys())

    def _relative(self, path: Path) -> str:
        for root in self.roots:
            try:
                return str(path.relative_to(root))
            except ValueError:
                continue
        return str(path)

    def _idf(self, term: str) -> float:
        n = len(self.docs) or 1
        df = self._df.get(term, 0)
        return math.log((n + 1) / (df + 1)) + 1.0

    def search(self, query: str, k: int = 3) -> list[dict]:
        query_terms = tokenize(query)
        if not query_terms or not self.docs:
            return []

        scores: list[tuple[float, Doc]] = []
        for doc in self.docs:
            total = 0.0
            for term in query_terms:
                tf = doc.tokens.get(term, 0)
                if tf:
                    total += self._idf(term) * (1 + math.log(tf))
            if total > 0:
                scores.append((total, doc))

        scores.sort(key=lambda pair: pair[0], reverse=True)
        results: list[dict] = []
        for score, doc in scores[: max(1, k)]:
            results.append(
                {
                    "path": self._relative(doc.path),
                    "title": doc.title,
                    "score": round(score, 3),
                    "snippet": self._snippet(doc.text, query_terms),
                }
            )
        return results

    @staticmethod
    def _snippet(text: str, query_terms: list[str], width: int = 320) -> str:
        lowered = text.lower()
        position = -1
        for term in query_terms:
            position = lowered.find(term)
            if position >= 0:
                break
        if position < 0:
            return text[:width].strip()
        start = max(0, position - width // 3)
        return text[start : start + width].strip().replace("\n", " ")
