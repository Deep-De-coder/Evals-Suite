"""Deterministic metrics for SOAP note evaluation (no LLM required)."""

import logging
import re
from typing import Optional, Tuple, Dict

try:
    from rouge_score import rouge_scorer
    ROUGE_AVAILABLE = True
except ImportError:
    ROUGE_AVAILABLE = False
    rouge_scorer = None

try:
    import sacrebleu
    SACREBLEU_AVAILABLE = True
except ImportError:
    SACREBLEU_AVAILABLE = False
    sacrebleu = None

logger = logging.getLogger(__name__)


def compute_rouge_l(reference: str, generated: str) -> float:
    """
    Compute ROUGE-L F1 between reference and generated text.
    
    Args:
        reference: Reference text
        generated: Generated text
        
    Returns:
        ROUGE-L F1 score in [0, 1]
    """
    if not ROUGE_AVAILABLE:
        logger.warning("rouge-score not available, skipping ROUGE-L computation")
        return 0.0
    
    try:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, generated)
        return scores["rougeL"].fmeasure
    except Exception as e:
        logger.warning(f"Error computing ROUGE-L: {e}")
        return 0.0


def compute_bleu(reference: str, generated: str) -> float:
    """
    Compute BLEU score between reference and generated text.
    
    Args:
        reference: Reference text
        generated: Generated text
        
    Returns:
        BLEU score in [0, 1] (normalized from percentage)
    """
    if not SACREBLEU_AVAILABLE:
        logger.warning("sacrebleu not available, skipping BLEU computation")
        return 0.0
    
    try:
        bleu = sacrebleu.corpus_bleu([generated], [[reference]])
        # sacrebleu returns percentage * 100; normalize to [0, 1]
        return bleu.score / 100.0
    except Exception as e:
        logger.warning(f"Error computing BLEU: {e}")
        return 0.0


def has_soap_structure(text: str) -> bool:
    """
    Check if text appears to contain SOAP sections (S:, O:, A:, P:).

    Args:
        text: Text to check

    Returns:
        True if SOAP structure is detected
    """
    text_upper = text.upper()
    # Check for at least 2 of the 4 SOAP sections
    sections_found = sum(
        1
        for section in ["S:", "O:", "A:", "P:"]
        if section in text_upper or f"SUBJECTIVE:" in text_upper
    )
    return sections_found >= 2


def _split_into_sentences(text: str) -> list[str]:
    """
    Split text into sentences using simple heuristics.

    Args:
        text: Text to split

    Returns:
        List of sentences (non-empty, stripped)
    """
    if not text.strip():
        return []
    # Simple sentence splitting: split on . ! ? followed by space or newline
    sentences = re.split(r"[.!?]+\s+", text)
    # Filter out empty sentences and very short fragments
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 3]
    return sentences


def compute_coverage_det(reference_note: str | None, generated_note: str) -> float | None:
    """
    Compute deterministic coverage: proportion of reference sentences found in generated note.

    Args:
        reference_note: Reference SOAP note (None in production mode)
        generated_note: Generated SOAP note

    Returns:
        Coverage score between 0.0 and 1.0, or None if reference_note is None
    """
    if reference_note is None:
        return None  # Cannot compute coverage without reference in production mode

    if not reference_note.strip():
        return 1.0 if not generated_note.strip() else 0.0

    ref_sentences = _split_into_sentences(reference_note)
    if not ref_sentences:
        return 1.0

    gen_lower = generated_note.lower()
    matched = sum(1 for sent in ref_sentences if sent.lower() in gen_lower)

    return matched / len(ref_sentences)


def compute_hallucination_rate_det(
    generated_note: str, transcript: str, reference_note: str | None = None
) -> float:
    """
    Compute deterministic hallucination rate: proportion of generated sentences
    not found in transcript (and optionally reference).

    Args:
        generated_note: Generated SOAP note
        transcript: Doctor-patient dialogue
        reference_note: Reference SOAP note (optional, None in production mode)

    Returns:
        Hallucination rate between 0.0 and 1.0 (higher = more hallucinations)
    """
    if not generated_note.strip():
        return 0.0

    gen_sentences = _split_into_sentences(generated_note)
    if not gen_sentences:
        return 0.0

    # Combine transcript and reference (if available) for checking
    source_text = transcript.lower()
    if reference_note:
        source_text = (transcript + " " + reference_note).lower()

    hallucinated = sum(
        1 for sent in gen_sentences if sent.lower() not in source_text
    )

    return hallucinated / len(gen_sentences)


def compute_negation_aware_hallucination_rate_det(
    generated_note: str, transcript: str, reference_note: str | None = None
) -> Tuple[float, Dict[str, int]]:
    """
    Compute negation-aware deterministic hallucination rate.
    
    Uses signature matching to handle negated/uncertain statements correctly.
    
    Args:
        generated_note: Generated SOAP note
        transcript: Doctor-patient dialogue
        reference_note: Reference SOAP note (optional, None in production mode)
        
    Returns:
        Tuple of (hallucination_rate, stats_dict)
        stats_dict includes: negated_claims, uncertain_claims, negation_mismatches
    """
    from .negation import (
        tokenize_sentences,
        sentence_signature,
        build_signature_index,
        match_signatures,
        classify_polarity,
    )
    
    if not generated_note.strip():
        return (0.0, {"negated_claims": 0, "uncertain_claims": 0, "negation_mismatches": 0})
    
    gen_sentences = tokenize_sentences(generated_note)
    if not gen_sentences:
        return (0.0, {"negated_claims": 0, "uncertain_claims": 0, "negation_mismatches": 0})
    
    # Build signature index for source (transcript + reference if available)
    source_text = transcript
    if reference_note:
        source_text = transcript + " " + reference_note
    
    source_signatures = build_signature_index(source_text)
    
    # Stats tracking
    negated_claims = 0
    uncertain_claims = 0
    negation_mismatches = 0
    hallucinated_count = 0
    
    # Check each generated sentence
    for gen_sent in gen_sentences:
        gen_sig = sentence_signature(gen_sent)
        gen_polarity, _ = gen_sig
        
        # Track polarity stats
        polarity_info = classify_polarity(gen_sent)
        if polarity_info["is_negated"]:
            negated_claims += 1
        if polarity_info["is_uncertain"]:
            uncertain_claims += 1
        
        # Try to match against any source signature
        matched = False
        polarity_mismatch = False
        
        for source_sig in source_signatures:
            if match_signatures(gen_sig, source_sig):
                matched = True
                break
            else:
                # Check if concepts match but polarity doesn't
                _, gen_concepts = gen_sig
                source_polarity, source_concepts = source_sig
                concept_overlap = gen_concepts & source_concepts
                if len(concept_overlap) >= 2:
                    # Concepts match but signatures don't - likely polarity mismatch
                    if (gen_polarity == "NEG" and source_polarity == "AFFIRM") or \
                       (gen_polarity == "AFFIRM" and source_polarity == "NEG"):
                        polarity_mismatch = True
        
        if not matched:
            hallucinated_count += 1
            if polarity_mismatch:
                negation_mismatches += 1
    
    rate = hallucinated_count / max(1, len(gen_sentences))
    
    stats = {
        "negated_claims": negated_claims,
        "uncertain_claims": uncertain_claims,
        "negation_mismatches": negation_mismatches,
    }
    
    return (rate, stats)


def compute_negation_aware_coverage_det(
    generated_note: str, reference_note: str
) -> Tuple[float | None, Dict[str, int]]:
    """
    Compute negation-aware deterministic coverage.
    
    Uses signature matching to handle negated/uncertain statements correctly.
    
    Args:
        generated_note: Generated SOAP note
        reference_note: Reference SOAP note
        
    Returns:
        Tuple of (coverage_score, stats_dict)
        coverage_score is None if reference_note is None/empty
        stats_dict includes: negated_claims, uncertain_claims, negation_mismatches
    """
    from .negation import (
        build_signature_index,
        sentence_signature,
        match_signatures,
        classify_polarity,
        tokenize_sentences,
    )
    
    if not reference_note or not reference_note.strip():
        return (None, {"negated_claims": 0, "uncertain_claims": 0, "negation_mismatches": 0})
    
    if not generated_note.strip():
        return (0.0, {"negated_claims": 0, "uncertain_claims": 0, "negation_mismatches": 0})
    
    # Build signature indices
    ref_signatures = build_signature_index(reference_note)
    gen_signatures = build_signature_index(generated_note)
    
    if not ref_signatures:
        return (1.0, {"negated_claims": 0, "uncertain_claims": 0, "negation_mismatches": 0})
    
    # Stats tracking
    negated_claims = 0
    uncertain_claims = 0
    negation_mismatches = 0
    
    # Check each reference signature against generated signatures
    matched_count = 0
    # Build a mapping from signatures back to sentences for stats
    ref_sentences = tokenize_sentences(reference_note)
    ref_sig_to_sent = {}
    for i, ref_sent in enumerate(ref_sentences):
        if i < len(ref_signatures):
            ref_sig_to_sent[ref_signatures[i]] = ref_sent
    
    for ref_sig in ref_signatures:
        ref_polarity, ref_concepts = ref_sig
        
        # Track polarity stats from reference sentence
        ref_sent = ref_sig_to_sent.get(ref_sig, "")
        if ref_sent:
            polarity_info = classify_polarity(ref_sent)
            if polarity_info["is_negated"]:
                negated_claims += 1
            if polarity_info["is_uncertain"]:
                uncertain_claims += 1
        
        matched = False
        polarity_mismatch = False
        
        for gen_sig in gen_signatures:
            if match_signatures(ref_sig, gen_sig):
                matched = True
                break
            else:
                # Check for polarity mismatch
                gen_polarity, gen_concepts = gen_sig
                concept_overlap = ref_concepts & gen_concepts
                if len(concept_overlap) >= 2:
                    if (ref_polarity == "NEG" and gen_polarity == "AFFIRM") or \
                       (ref_polarity == "AFFIRM" and gen_polarity == "NEG"):
                        polarity_mismatch = True
        
        if matched:
            matched_count += 1
        elif polarity_mismatch:
            negation_mismatches += 1
    
    coverage = matched_count / max(1, len(ref_signatures))
    
    stats = {
        "negated_claims": negated_claims,
        "uncertain_claims": uncertain_claims,
        "negation_mismatches": negation_mismatches,
    }
    
    return (coverage, stats)

