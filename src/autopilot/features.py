import re

from pydantic import BaseModel

HARD = r"\b(design|analy[sz]e|justify|prove|derive|evaluate|diagnose|propose|plan|argue|strategy|trade-?offs?|why|reason|decide)\b"
MEDIUM = r"\b(summari[sz]e|explain|compare|classify|categori[sz]e|describe|list|pros|cons|difference|identify|outline)\b"
SIMPLE = r"\b(convert|extract|replace|remove|sort|count|format|capitalize|change|copy)\b"
CONSTRAINT = r"\b(and|without|must|only|with|under|while|but)\b"
OUTPUT_FORMAT = r"\b(table|json|steps|schema|bullet\w*|list)\b"


class Features(BaseModel):
    word_count: int
    avg_word_length: float
    hard_words: int
    medium_words: int
    simple_words: int
    constraints: int
    has_context: int
    format_words: int
    questions: int
    sentences: int


def extract_features(prompt: str) -> Features:
    text = prompt.lower()
    words = prompt.split()
    return Features(
        word_count=len(words),
        avg_word_length=sum(map(len, words)) / max(len(words), 1),
        hard_words=len(re.findall(HARD, text)),
        medium_words=len(re.findall(MEDIUM, text)),
        simple_words=len(re.findall(SIMPLE, text)),
        constraints=len(re.findall(CONSTRAINT, text)) + text.count(","),
        has_context=int(":" in prompt),
        format_words=len(re.findall(OUTPUT_FORMAT, text)),
        questions=prompt.count("?"),
        sentences=len(re.findall(r"[.?!](\s|$)", prompt)),
    )