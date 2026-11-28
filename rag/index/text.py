"""Tokenization for BM25: Ukrainian needs at least light stemming, or 'відрядження' / 'відрядженні' /
'відряджень' are three different terms and lexical search misses most inflected forms.

A suffix-stripping stemmer (no dictionary, no dependency) is enough for ranking: it only has to map
word forms of one lemma to one key, it does not have to produce a real lemma. Legal numbers are kept
whole: '170.9.1' is the most precise token a question about the Tax Code can contain.
"""

from __future__ import annotations

import re

TOKEN = re.compile(r"\d+(?:\.\d+)+|[^\W_]+(?:'[^\W_]+)*")

# Longest first. Noun / adjective / verb endings of Ukrainian (and the few Russian forms in old acts).
SUFFIXES = sorted("""
ування ювання ання ення іння ість ості остю
ими ими ями ами ові еві ого ому ому ими ій ий ої ою ею ях ах ів їв ам ям ом ем им их іх
ати яти ити іти ути ться ися ись ала ало али ила ило или ена ено ені ене ний ній на не ні
ий ій а я у ю і ї и о е ь й є
""".split(), key=len, reverse=True)

STOPWORDS = set("""
і й та а але або чи що як який яка яке які це цей ця ці той та те ті в у на до з із зі за від по при про
для без між під над через після перед не ні так так же ж би б є бути був була було були буде
його її їх він вона воно вони ми ви я ти свій своя своє свої тому також лише тільки якщо коли де
""".split())


STEM_LEN = 6   # prefix truncation after suffix stripping: the usual cheap stemmer for Slavic languages


def stem(word: str) -> str:
    """Strip the longest known ending (keeping >= 3 letters), then truncate to STEM_LEN.
    'фіскальний' / 'фіскального' -> 'фіскал'; 'чек' / 'чека' / 'чеків' -> 'чек'."""
    if word.isdigit() or "." in word or len(word) <= 3:
        return word
    keep = 4 if len(word) >= 6 else 3              # 'добові' -> 'добов', not 'доб'
    for suf in SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= keep:
            word = word[: -len(suf)]
            break
    return word[:STEM_LEN]


def tokenize(text: str) -> list[str]:
    text = text.casefold().replace("’", "'").replace("ʼ", "'")
    return [stem(t) for t in TOKEN.findall(text) if t not in STOPWORDS]
