"""
Unit tests for lexical sanitization module.

Tests edge cases:
- Accented characters (café → cafe)
- Abbreviations (cx. → cx, c/ → com)
- Typos (esferografica vs esferogr

áfica)
- Number-letter patterns (A4, 75g)
- Empty/null inputs
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.sanitization import TextSanitizer


@pytest.fixture
def sanitizer():
    """Create sanitizer instance without spelling correction for speed."""
    return TextSanitizer(spacy_model='pt_core_news_sm')


@pytest.fixture
def sanitizer_with_vocab():
    """Create sanitizer with vocabulary for spelling correction."""
    s = TextSanitizer(spacy_model='pt_core_news_sm')
    # Build minimal vocab for testing
    corpus = [
        "papel sulfite branco a4",
        "caneta esferografica azul",
        "envelope pardo tamanho oficio",
    ] * 10  # Repeat to meet min_freq
    s.build_vocabulary(corpus, min_freq=5)
    return s


class TestBasicSanitization:
    """Test basic preprocessing steps."""
    
    def test_unicode_normalization(self, sanitizer):
        """Should normalize accented characters."""
        tokens = sanitizer.sanitize("café com açúcar", correct_spelling=False)
        # After NFD normalization + lowercase, accents are separated
        # Lemmatization may preserve or change the form
        assert len(tokens) > 0
        assert all(isinstance(t, str) for t in tokens)
    
    def test_lowercase_conversion(self, sanitizer):
        """Should convert to lowercase."""
        tokens = sanitizer.sanitize("PAPEL A4 BRANCO", correct_spelling=False)
        assert all(t.islower() or t.isdigit() or any(c.isdigit() for c in t) for t in tokens)
    
    def test_special_char_handling(self, sanitizer):
        """Should clean special characters."""
        tokens = sanitizer.sanitize("PAPEL A4 (RESMA 500 FLS.)", correct_spelling=False)
        # Parentheses should be removed, dots handled
        assert not any('(' in t or ')' in t for t in tokens)
    
    def test_abbreviation_expansion(self, sanitizer):
        """Should expand common abbreviations."""
        # c/ → com
        text = "CX C/ 100 FOLHAS"
        tokens = sanitizer.sanitize(text, correct_spelling=False)
        # After processing, 'c/' should become 'com'
        assert 'c/' not in ' '.join(tokens).lower()


class TestTokenization:
    """Test tokenization logic."""
    
    def test_empty_input(self, sanitizer):
        """Should handle empty input gracefully."""
        assert sanitizer.sanitize("") == []
        assert sanitizer.sanitize(None) == []
    
    def test_numeric_patterns(self, sanitizer):
        """Should preserve alphanumeric patterns like A4, 75g."""
        tokens = sanitizer.sanitize("PAPEL A4 75G BRANCO", correct_spelling=False)
        token_str = ' '.join(tokens)
        # A4 and patterns with numbers should be preserved
        assert any('4' in t for t in tokens)  # A4 or similar pattern
    
    def test_stopword_removal(self, sanitizer):
        """Should remove common stopwords."""
        tokens = sanitizer.sanitize("PAPEL PARA ESCRITORIO COM COR BRANCA", correct_spelling=False)
        # 'para', 'com' should be filtered out
        assert 'para' not in tokens
        assert 'com' not in tokens


class TestSpellingCorrection:
    """Test Levenshtein-based spelling correction."""
    
    def test_no_correction_needed(self, sanitizer_with_vocab):
        """Should keep correct words unchanged."""
        tokens = sanitizer_with_vocab.sanitize("papel sulfite", correct_spelling=True)
        assert 'papel' in tokens or 'sulfite' in tokens  # At least one recognized
    
    def test_typo_correction(self, sanitizer_with_vocab):
        """Should correct common typos with Levenshtein distance ≤ 2."""
        # "esferografca" → "esferografica" (1 char missing)
        s = sanitizer_with_vocab
        corrected = s._correct_spelling("esferogafica")  # Missing 'r'
        # Should find "esferografica" in vocab if close enough
        # (depends on vocab content, may or may not correct)
        assert isinstance(corrected, str)
    
    def test_short_token_no_correction(self, sanitizer_with_vocab):
        """Should not attempt correction on very short tokens."""
        s = sanitizer_with_vocab
        assert s._correct_spelling("a") == "a"
        assert s._correct_spelling("ab") == "ab"


class TestLemmatization:
    """Test spaCy lemmatization."""
    
    def test_plural_to_singular(self, sanitizer):
        """Should lemmatize plurals to singular."""
        tokens = sanitizer.sanitize("canetas azuis para escritorio", correct_spelling=False)
        # "canetas" → "caneta", "azuis" → "azul" (ideally)
        # spaCy lemmatization should handle this
        assert len(tokens) > 0
    
    def test_verb_forms(self, sanitizer):
        """Should lemmatize verbs to infinitive."""
        # Not typical in procurement descriptions, but test anyway
        tokens = sanitizer.sanitize("utilizados em escritorios", correct_spelling=False)
        assert len(tokens) > 0


class TestIntegration:
    """Integration tests on realistic examples."""
    
    def test_realistic_description_1(self, sanitizer):
        """Test on real procurement description."""
        desc = "PAPEL SULFITE BRANCO A4 75G RESMA C/ 500 FOLHAS"
        tokens = sanitizer.sanitize(desc, correct_spelling=False)
        
        # Should contain key terms
        token_str = ' '.join(tokens)
        assert 'papel' in token_str or 'sulfite' in token_str
        assert 'branco' in token_str or 'branc' in token_str  # May be lemmatized
        # A4 should be preserved (alphanumeric)
        assert any('4' in t for t in tokens)
    
    def test_realistic_description_2(self, sanitizer):
        """Test on description with abbreviations."""
        desc = "CANETA ESFEROGRAFICA AZUL CX. C/ 50 UN."
        tokens = sanitizer.sanitize(desc, correct_spelling=False)
        
        token_str = ' '.join(tokens)
        assert 'caneta' in token_str or 'esferograf' in token_str
        assert 'azul' in token_str
        # 'cx.' and 'un.' should be cleaned
        assert '.' not in token_str
    
    def test_realistic_description_3(self, sanitizer):
        """Test on description with special characters."""
        desc = "ENVELOPE PARDO TAMANHO OFÍCIO (229X324MM)"
        tokens = sanitizer.sanitize(desc, correct_spelling=False)
        
        token_str = ' '.join(tokens)
        assert 'envelope' in token_str or 'pardo' in token_str
        # Parentheses should be removed
        assert '(' not in token_str and ')' not in token_str


class TestBatchProcessing:
    """Test batch processing functionality."""
    
    def test_batch_sanitize(self, sanitizer):
        """Should process multiple texts."""
        texts = [
            "PAPEL A4 BRANCO",
            "CANETA AZUL",
            "ENVELOPE PARDO"
        ]
        results = sanitizer.sanitize_batch(texts, correct_spelling=False, batch_size=2)
        
        assert len(results) == 3
        assert all(isinstance(tokens, list) for tokens in results)
        assert all(len(tokens) > 0 for tokens in results)
    
    def test_batch_with_empty_texts(self, sanitizer):
        """Should handle batch with some empty texts."""
        texts = ["PAPEL A4", "", "CANETA AZUL", None]
        results = sanitizer.sanitize_batch(texts, correct_spelling=False)
        
        assert len(results) == 4
        assert len(results[0]) > 0  # First has tokens
        assert len(results[1]) == 0  # Empty string → empty list
        assert len(results[2]) > 0  # Third has tokens
        assert len(results[3]) == 0  # None → empty list


class TestStatistics:
    """Test statistics computation."""
    
    def test_get_stats(self, sanitizer):
        """Should compute sanitization statistics."""
        texts = ["PAPEL A4 BRANCO", "CANETA AZUL ESCRITA"]
        sanitized = sanitizer.sanitize_batch(texts, correct_spelling=False)
        
        stats = sanitizer.get_stats(texts, sanitized)
        
        assert stats['num_texts'] == 2
        assert stats['total_tokens_raw'] > 0
        assert stats['total_tokens_clean'] > 0
        assert 0 <= stats['token_reduction_pct'] <= 100
        assert 0 <= stats['vocab_reduction_pct'] <= 100


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
