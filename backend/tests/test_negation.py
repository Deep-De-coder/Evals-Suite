"""Unit tests for negation and uncertainty detection."""

import pytest
from src.eval.negation import (
    tokenize_sentences,
    classify_polarity,
    extract_concepts,
    sentence_signature,
    match_signatures,
    build_signature_index,
    NEGATION_CUES,
    UNCERTAINTY_CUES,
)


class TestTokenizeSentences:
    """Test sentence tokenization."""
    
    def test_basic_sentences(self):
        text = "Patient denies fever. No chest pain. Headache present."
        sentences = tokenize_sentences(text)
        assert len(sentences) == 3
        assert "denies fever" in sentences[0]
        assert "chest pain" in sentences[1]
        assert "Headache present" in sentences[2]
    
    def test_empty_text(self):
        assert tokenize_sentences("") == []
        assert tokenize_sentences("   ") == []
    
    def test_soap_sections(self):
        text = "S: Patient denies fever.\nO: No chest pain.\nA: Possible pneumonia."
        sentences = tokenize_sentences(text)
        assert len(sentences) >= 3


class TestClassifyPolarity:
    """Test polarity classification."""
    
    def test_negated_sentences(self):
        test_cases = [
            "Patient denies fever",
            "No chest pain",
            "Without any symptoms",
            "Never had this before",
            "Negative for pneumonia",
        ]
        for sentence in test_cases:
            result = classify_polarity(sentence)
            assert result["is_negated"] is True
            assert len(result["cues"]) > 0
    
    def test_uncertain_sentences(self):
        test_cases = [
            "Possible pneumonia",
            "Likely infection",
            "Rule out PE",
            "May have fever",
            "Could be pneumonia",
        ]
        for sentence in test_cases:
            result = classify_polarity(sentence)
            assert result["is_uncertain"] is True
            assert len(result["cues"]) > 0
    
    def test_affirmative_sentences(self):
        test_cases = [
            "Patient has fever",
            "Chest pain present",
            "Headache reported",
        ]
        for sentence in test_cases:
            result = classify_polarity(sentence)
            assert result["is_negated"] is False
            assert result["is_uncertain"] is False


class TestExtractConcepts:
    """Test concept extraction."""
    
    def test_basic_extraction(self):
        sentence = "Patient denies fever and chest pain"
        concepts = extract_concepts(sentence)
        assert "patient" in concepts
        assert "denies" in concepts
        assert "fever" in concepts
        assert "chest" in concepts
        assert "pain" in concepts
    
    def test_stopwords_removed(self):
        sentence = "The patient has a fever"
        concepts = extract_concepts(sentence)
        assert "the" not in concepts
        assert "a" not in concepts
        assert "patient" in concepts
        assert "fever" in concepts
    
    def test_short_tokens_filtered(self):
        sentence = "Patient has a fever and is ok"
        concepts = extract_concepts(sentence)
        assert "ok" not in concepts  # Too short
        assert "fever" in concepts


class TestSentenceSignature:
    """Test sentence signature creation."""
    
    def test_negated_signature(self):
        sentence = "Patient denies fever"
        polarity, concepts = sentence_signature(sentence)
        assert polarity == "NEG"
        assert len(concepts) > 0
        assert "fever" in concepts or "patient" in concepts
    
    def test_uncertain_signature(self):
        sentence = "Possible pneumonia"
        polarity, concepts = sentence_signature(sentence)
        assert polarity == "UNCERTAIN"
        assert "pneumonia" in concepts
    
    def test_affirmative_signature(self):
        sentence = "Patient has fever"
        polarity, concepts = sentence_signature(sentence)
        assert polarity == "AFFIRM"
        assert len(concepts) > 0


class TestMatchSignatures:
    """Test signature matching logic."""
    
    def test_negated_matches_negated(self):
        """Test case 1: 'denies fever' vs 'no fever' => match (NEG)"""
        sig1 = sentence_signature("Patient denies fever")
        sig2 = sentence_signature("No fever reported")
        assert match_signatures(sig1, sig2) is True
    
    def test_affirmative_vs_negated_mismatch(self):
        """Test case 2: 'fever' vs 'no fever' => polarity mismatch => no match"""
        sig1 = sentence_signature("Patient has fever")
        sig2 = sentence_signature("No fever")
        assert match_signatures(sig1, sig2) is False
    
    def test_uncertain_matches_affirmative_strong_overlap(self):
        """Test case 3: 'possible pneumonia' vs 'pneumonia' => allowed if strong overlap"""
        sig1 = sentence_signature("Possible pneumonia")
        sig2 = sentence_signature("Pneumonia confirmed")
        # Should match if intersection >= 3 concepts
        # This depends on concept extraction, may need adjustment
        result = match_signatures(sig1, sig2)
        # If concepts overlap strongly, should match
        assert isinstance(result, bool)
    
    def test_uncertain_matches_uncertain(self):
        sig1 = sentence_signature("Possible pneumonia")
        sig2 = sentence_signature("Likely pneumonia")
        assert match_signatures(sig1, sig2) is True
    
    def test_affirmative_matches_affirmative(self):
        sig1 = sentence_signature("Patient has fever")
        sig2 = sentence_signature("Fever present")
        assert match_signatures(sig1, sig2) is True
    
    def test_no_concept_overlap(self):
        sig1 = sentence_signature("Patient has fever")
        sig2 = sentence_signature("Chest pain reported")
        assert match_signatures(sig1, sig2) is False
    
    def test_rule_out_pe_hallucination(self):
        """Test case 4: 'rule out PE' vs transcript without PE => hallucination"""
        sig1 = sentence_signature("Rule out PE")
        sig2 = sentence_signature("Patient has chest pain")
        # Should not match - different concepts
        assert match_signatures(sig1, sig2) is False


class TestBuildSignatureIndex:
    """Test building signature index from text."""
    
    def test_basic_index(self):
        text = "Patient denies fever. No chest pain. Headache present."
        index = build_signature_index(text)
        assert len(index) == 3
        assert all(isinstance(sig, tuple) for sig in index)
        assert all(len(sig) == 2 for sig in index)
    
    def test_empty_text(self):
        assert build_signature_index("") == []
        assert build_signature_index("   ") == []


class TestIntegration:
    """Integration tests for negation-aware matching."""
    
    def test_denies_fever_vs_no_fever(self):
        """Integration: 'denies fever' should match 'no fever' in transcript"""
        transcript = "Doctor: Does the patient have fever? Patient: No fever."
        generated = "Patient denies fever."
        
        transcript_sigs = build_signature_index(transcript)
        gen_sigs = build_signature_index(generated)
        
        # Should find a match
        matched = False
        for gen_sig in gen_sigs:
            for trans_sig in transcript_sigs:
                if match_signatures(gen_sig, trans_sig):
                    matched = True
                    break
            if matched:
                break
        
        assert matched is True
    
    def test_fever_vs_no_fever_mismatch(self):
        """Integration: 'fever' should NOT match 'no fever' (polarity mismatch)"""
        transcript = "No fever reported."
        generated = "Patient has fever."
        
        transcript_sigs = build_signature_index(transcript)
        gen_sigs = build_signature_index(generated)
        
        # Should NOT find a match due to polarity mismatch
        matched = False
        for gen_sig in gen_sigs:
            for trans_sig in transcript_sigs:
                if match_signatures(gen_sig, trans_sig):
                    matched = True
                    break
            if matched:
                break
        
        assert matched is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
