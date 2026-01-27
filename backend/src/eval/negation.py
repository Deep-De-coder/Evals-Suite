"""Negation and uncertainty awareness for deterministic evaluation."""

import re
from typing import Dict, List, Set, Tuple, FrozenSet

# Negation cues
NEGATION_CUES: Set[str] = {
    "no", "not", "denies", "deny", "without", "never", "negative for",
    "absent", "absence", "lacks", "free of", "ruled out", "r/o",
    "exclude", "excludes", "excluded"
}

# Uncertainty cues
UNCERTAINTY_CUES: Set[str] = {
    "possible", "likely", "unlikely", "probable", "rule out", "r/o",
    "suspect", "suggests", "may", "might", "could", "concern for",
    "questionable", "uncertain", "unclear", "equivocal", "indeterminate",
    "consider", "considering", "potential", "potentially"
}

# Simple stopwords (medical context - minimal set)
STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "should", "could", "may", "might", "can", "this", "that",
    "these", "those", "it", "its", "he", "she", "they", "we", "you"
}


def tokenize_sentences(text: str) -> List[str]:
    """
    Split text into sentences robustly.
    
    Args:
        text: Input text
        
    Returns:
        List of sentence strings (non-empty, stripped)
    """
    if not text.strip():
        return []
    
    # Split on sentence endings followed by space/capital or newline
    # Also handle SOAP section headers
    sentences = re.split(
        r"(?<=[.!?])\s+(?=[A-Z])|(?<=\n)(?=[SOAP]:)|(?<=[.!?])\n+(?=[A-Z])",
        text
    )
    
    # Filter and clean
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 2]
    return sentences


def classify_polarity(sentence: str) -> Dict:
    """
    Classify sentence polarity (negated, uncertain, or affirmative).
    
    Args:
        sentence: Input sentence
        
    Returns:
        Dict with keys: is_negated (bool), is_uncertain (bool), cues (list[str])
    """
    sentence_lower = sentence.lower()
    
    # Check for negation cues
    neg_cues_found = [cue for cue in NEGATION_CUES if cue in sentence_lower]
    is_negated = len(neg_cues_found) > 0
    
    # Check for uncertainty cues
    uncert_cues_found = [cue for cue in UNCERTAINTY_CUES if cue in sentence_lower]
    is_uncertain = len(uncert_cues_found) > 0
    
    # Note: if both present, negation takes precedence in signature
    all_cues = neg_cues_found + uncert_cues_found
    
    return {
        "is_negated": is_negated,
        "is_uncertain": is_uncertain,
        "cues": all_cues
    }


def extract_concepts(sentence: str) -> Set[str]:
    """
    Extract medical concepts from sentence.
    
    Args:
        sentence: Input sentence
        
    Returns:
        Set of concept tokens (lowercase, alphanumeric, length >= 3, no stopwords)
    """
    # Remove punctuation except hyphens (for compound terms)
    text = re.sub(r"[^\w\s-]", " ", sentence)
    
    # Tokenize
    tokens = text.lower().split()
    
    # Filter: keep alphanumeric tokens, length >= 3, not stopwords
    concepts = set()
    for token in tokens:
        # Remove trailing/leading hyphens
        token = token.strip("-")
        # Keep if alphanumeric, length >= 3, not stopword
        if token.isalnum() and len(token) >= 3 and token not in STOPWORDS:
            concepts.add(token)
    
    return concepts


def sentence_signature(sentence: str) -> Tuple[str, FrozenSet[str]]:
    """
    Create a signature for a sentence: (polarity, concepts).
    
    Args:
        sentence: Input sentence
        
    Returns:
        Tuple of (polarity, frozenset(concepts))
        polarity: "NEG", "UNCERTAIN", or "AFFIRM"
    """
    polarity_info = classify_polarity(sentence)
    concepts = extract_concepts(sentence)
    
    # Determine polarity
    if polarity_info["is_negated"]:
        polarity = "NEG"
    elif polarity_info["is_uncertain"]:
        polarity = "UNCERTAIN"
    else:
        polarity = "AFFIRM"
    
    return (polarity, frozenset(concepts))


def match_signatures(sig_a: Tuple[str, FrozenSet[str]], sig_b: Tuple[str, FrozenSet[str]]) -> bool:
    """
    Check if two sentence signatures match.
    
    Matching rules:
    - Concept overlap: Jaccard >= 0.5 OR intersection size >= 2
    - Polarity rules:
      * AFFIRM matches AFFIRM
      * NEG matches NEG (strict - no AFFIRM vs NEG)
      * UNCERTAIN can match AFFIRM only if strong concept overlap (intersection >= 3)
      * UNCERTAIN matches UNCERTAIN
      * NEG matches NEG
    
    Args:
        sig_a: (polarity, concepts) tuple
        sig_b: (polarity, concepts) tuple
        
    Returns:
        True if signatures match
    """
    polarity_a, concepts_a = sig_a
    polarity_b, concepts_b = sig_b
    
    # Compute concept overlap
    intersection = concepts_a & concepts_b
    union = concepts_a | concepts_b
    
    if len(union) == 0:
        return False
    
    jaccard = len(intersection) / len(union)
    intersection_size = len(intersection)
    
    # Concept overlap threshold: Jaccard >= 0.5 OR intersection >= 2
    has_concept_overlap = jaccard >= 0.5 or intersection_size >= 2
    
    if not has_concept_overlap:
        return False
    
    # Polarity matching rules
    if polarity_a == "NEG" and polarity_b == "NEG":
        return True
    if polarity_a == "NEG" or polarity_b == "NEG":
        # NEG must match NEG - no mixing with AFFIRM
        return False
    
    if polarity_a == "AFFIRM" and polarity_b == "AFFIRM":
        return True
    
    if polarity_a == "UNCERTAIN" and polarity_b == "UNCERTAIN":
        return True
    
    # UNCERTAIN can match AFFIRM only if strong concept overlap (intersection >= 3)
    if (polarity_a == "UNCERTAIN" and polarity_b == "AFFIRM") or \
       (polarity_a == "AFFIRM" and polarity_b == "UNCERTAIN"):
        return intersection_size >= 3
    
    return False


def build_signature_index(text: str) -> List[Tuple[str, FrozenSet[str]]]:
    """
    Build a list of sentence signatures from text.
    
    Args:
        text: Input text
        
    Returns:
        List of (polarity, concepts) signatures
    """
    sentences = tokenize_sentences(text)
    signatures = [sentence_signature(s) for s in sentences]
    return signatures
