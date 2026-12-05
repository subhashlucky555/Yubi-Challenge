"""Stage 1 Aho-Corasick multi-pattern DFA + bounded RapidFuzz ASR-noise matcher."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from rapidfuzz import fuzz


@dataclass(frozen=True)
class PatternHit:
    """Matched lexical category and pattern."""

    category: str
    pattern: str
    score: float


class AhoCorasickAutomaton:
    """
    O(n + m + z) single-pass multi-pattern failure-link automaton compiled from PolicySpec.
    """

    def __init__(self, labeled_patterns: list[tuple[str, str]]) -> None:
        # Each node: transitions dict[char, int], fail int, outputs list[(category, pattern)]
        self._next: list[dict[str, int]] = [{}]
        self._fail: list[int] = [0]
        self._out: list[list[tuple[str, str]]] = [[]]
        self._patterns: list[tuple[str, str]] = []

        for category, raw_pat in labeled_patterns:
            pat = raw_pat.strip().lower()
            if not pat:
                continue
            self._patterns.append((category, pat))
            state = 0
            for ch in pat:
                nxt = self._next[state].get(ch)
                if nxt is None:
                    nxt = len(self._next)
                    self._next[state][ch] = nxt
                    self._next.append({})
                    self._fail.append(0)
                    self._out.append([])
                state = nxt
            self._out[state].append((category, pat))

        # Build BFS failure links
        queue: deque[int] = deque()
        for ch, nxt in self._next[0].items():
            self._fail[nxt] = 0
            queue.append(nxt)

        while queue:
            r = queue.popleft()
            for ch, s in self._next[r].items():
                queue.append(s)
                f = self._fail[r]
                while f != 0 and ch not in self._next[f]:
                    f = self._fail[f]
                self._fail[s] = self._next[f].get(ch, 0)
                if self._out[self._fail[s]]:
                    self._out[s].extend(self._out[self._fail[s]])

    def scan(self, lexical_text: str, enable_fuzzy: bool = True) -> list[PatternHit]:
        """Single-pass Aho-Corasick scan with bounded ASR-typo fuzzy fallback."""
        hits: list[PatternHit] = []
        seen: set[tuple[str, str]] = set()
        state = 0

        for ch in lexical_text:
            while state != 0 and ch not in self._next[state]:
                state = self._fail[state]
            state = self._next[state].get(ch, 0)
            if self._out[state]:
                for category, pat in self._out[state]:
                    key = (category, pat)
                    if key not in seen:
                        seen.add(key)
                        hits.append(PatternHit(category=category, pattern=pat, score=1.0))

        # Bounded fuzzy rescue for ASR typos (e.g., "police cas", "mat cal kro")
        if enable_fuzzy and not hits and len(lexical_text) >= 8:
            for category, pat in self._patterns:
                if len(pat) < 8:
                    continue
                ratio = fuzz.partial_ratio(pat, lexical_text)
                if ratio >= 88.0:
                    key = (category, pat)
                    if key not in seen:
                        seen.add(key)
                        hits.append(PatternHit(category=category, pattern=pat, score=round(ratio / 100.0, 3)))
        return hits
