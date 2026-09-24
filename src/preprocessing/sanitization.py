"""
Lexical sanitization module for procurement item descriptions.

Implements preprocessing pipeline following paper Section 4.3:
- Unicode normalization (NFD)
- Lowercase conversion
- Special character handling
- Tokenization using spaCy Portuguese model
- Levenshtein-based spelling correction
- Lemmatization (noun form reduction)

Output: Clean token lists ready for vectorization.
"""

import re
import unicodedata
from typing import List, Dict, Optional, Tuple
from collections import Counter
import Levenshtein
import spacy
from tqdm import tqdm


class TextSanitizer:
    """
    Sanitizes unstructured procurement descriptions into clean tokens.
    
    Attributes:
        nlp: spaCy Portuguese language model
        vocab_freq: Frequency dictionary for spelling correction
        correction_cache: Cache for corrected terms (performance optimization)
    """
    
    def __init__(self, spacy_model: str = 'pt_core_news_sm'):
        """
        Initialize sanitizer with spaCy model.
        
        Args:
            spacy_model: Name of spaCy Portuguese model to load
                        Default: 'pt_core_news_sm'
                        For better accuracy use: 'pt_core_news_lg'
        """
        try:
            self.nlp = spacy.load(spacy_model, disable=['parser', 'ner'])
        except OSError:
            print(f"Downloading spaCy model '{spacy_model}'...")
            import subprocess
            subprocess.run(['python', '-m', 'spacy', 'download', spacy_model], check=True)
            self.nlp = spacy.load(spacy_model, disable=['parser', 'ner'])
        
        # Only keep components needed for lemmatization
        self.nlp.max_length = 2_000_000  # Handle long texts
        
        self.vocab_freq: Optional[Counter] = None
        self.correction_cache: Dict[str, str] = {}
    
    def build_vocabulary(self, texts: List[str], min_freq: int = 5) -> None:
        """
        Build frequency dictionary from corpus for spelling correction.
        
        Args:
            texts: List of raw descriptions
            min_freq: Minimum frequency to include word in vocabulary
        """
        print(f"Building vocabulary from {len(texts)} texts...")
        token_counter = Counter()
        
        for text in tqdm(texts, desc="Extracting tokens"):
            # Basic tokenization (pre-processing)
            tokens = self._basic_tokenize(text)
            token_counter.update(tokens)
        
        # Keep only frequent terms
        self.vocab_freq = Counter({
            word: count for word, count in token_counter.items()
            if count >= min_freq and len(word) > 2
        })
        
        print(f"Vocabulary size: {len(self.vocab_freq)} terms (min_freq={min_freq})")
    
    def sanitize(self, text: str, correct_spelling: bool = True) -> List[str]:
        """
        Apply full sanitization pipeline to a single text.
        
        Args:
            text: Raw description text
            correct_spelling: Whether to apply Levenshtein correction
        
        Returns:
            List of clean, lemmatized tokens
        """
        if not text or not isinstance(text, str):
            return []
        
        # Step 1: Unicode normalization (NFD decomposition)
        text = self._normalize_unicode(text)
        
        # Step 2: Lowercase
        text = text.lower()
        
        # Step 3: Special character handling
        text = self._clean_special_chars(text)
        
        # Step 4: Basic tokenization
        tokens = self._basic_tokenize(text)
        
        # Step 5: Spelling correction (optional, expensive)
        if correct_spelling and self.vocab_freq:
            tokens = [self._correct_spelling(token) for token in tokens]
        
        # Step 6: spaCy lemmatization
        tokens = self._lemmatize(tokens)
        
        # Step 7: Filter stopwords and short tokens
        tokens = self._filter_tokens(tokens)
        
        return tokens
    
    def sanitize_batch(self, texts: List[str], correct_spelling: bool = True, 
                      batch_size: int = 1000) -> List[List[str]]:
        """
        Sanitize multiple texts with progress tracking.
        
        Args:
            texts: List of raw descriptions
            correct_spelling: Whether to apply spelling correction
            batch_size: Process in chunks for memory efficiency
        
        Returns:
            List of token lists
        """
        results = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="Sanitizing texts"):
            batch = texts[i:i+batch_size]
            batch_results = [self.sanitize(text, correct_spelling) for text in batch]
            results.extend(batch_results)
        
        return results
    
    def _normalize_unicode(self, text: str) -> str:
        """
        Normalize Unicode to NFD (canonical decomposition).
        Separates base characters from accents.
        """
        return unicodedata.normalize('NFD', text)
    
    def _clean_special_chars(self, text: str) -> str:
        """
        Handle special characters and punctuation.
        
        Rules:
        - Keep alphanumeric, spaces, and common units (/, %, @)
        - Replace common abbreviation markers (. in "cx." → "cx")
        - Remove other punctuation
        """
        # Replace common patterns.
        # ATENCAO: estas regras sao aplicadas DEPOIS do lower() em sanitize(),
        # portanto os padroes precisam casar texto minusculo. Escritos em
        # maiusculas, os tres eram codigo morto -- nunca disparavam, e "c/"
        # sobrevivia intacto ate a tokenizacao.
        text = re.sub(r'\bcx\.', 'cx', text, flags=re.IGNORECASE)   # cx. -> cx
        text = re.sub(r'\bun\.', 'un', text, flags=re.IGNORECASE)   # un. -> un
        text = re.sub(r'\bc/', ' com ', text, flags=re.IGNORECASE)  # c/  -> com
        
        # Keep only alphanumeric, spaces, and % / @ (for units and emails)
        text = re.sub(r'[^a-z0-9\s%/@]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _basic_tokenize(self, text: str) -> List[str]:
        """Simple whitespace tokenization."""
        return [token for token in text.split() if token]
    
    def _correct_spelling(self, token: str) -> str:
        """
        Correct spelling using Levenshtein distance against vocabulary.
        
        Strategy:
        - If token in vocabulary: return as-is
        - If token in cache: return cached correction
        - Otherwise: find closest match with distance ≤ 2
        
        Args:
            token: Word to correct
        
        Returns:
            Corrected word (or original if no close match)
        """
        if not self.vocab_freq or len(token) <= 2:
            return token
        
        # Check cache
        if token in self.correction_cache:
            return self.correction_cache[token]
        
        # Already correct
        if token in self.vocab_freq:
            return token
        
        # Find closest match
        candidates = []
        for vocab_word in self.vocab_freq:
            # Quick filter: only compare words of similar length
            if abs(len(vocab_word) - len(token)) > 2:
                continue
            
            dist = Levenshtein.distance(token, vocab_word)
            if dist <= 2:
                candidates.append((vocab_word, dist, self.vocab_freq[vocab_word]))
        
        if candidates:
            # Prefer high-frequency corrections, break ties by distance
            best_match = min(candidates, key=lambda x: (x[1], -x[2]))[0]
            self.correction_cache[token] = best_match
            return best_match
        
        # No correction found
        self.correction_cache[token] = token
        return token
    
    def _lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Apply spaCy lemmatization (reduce to base noun form).
        
        Example: "canetas" → "caneta", "papéis" → "papel"
        """
        if not tokens:
            return []
        
        # Reconstruct text for spaCy processing
        text = ' '.join(tokens)
        doc = self.nlp(text)
        
        # Extract lemmas
        lemmas = [token.lemma_.lower() for token in doc if token.lemma_]
        
        return lemmas
    
    def _filter_tokens(self, tokens: List[str]) -> List[str]:
        """
        Filter out stopwords and very short tokens.
        
        Rules:
        - Remove tokens with length < 2 (except units like "a4", "kg")
        - Remove common procurement stopwords
        """
        # Domain-specific stopwords (procurement boilerplate)
        stopwords = {
            'o', 'a', 'de', 'do', 'da', 'em', 'no', 'na', 'com', 'para',
            'conforme', 'especificacao', 'descricao', 'item', 'unidade'
        }
        
        filtered = []
        for token in tokens:
            # Keep if:
            # - Length >= 2, or
            # - Alphanumeric pattern (e.g., "a4", "75g")
            if len(token) >= 2 or re.match(r'[a-z]+\d+|\d+[a-z]+', token):
                if token not in stopwords:
                    filtered.append(token)
        
        return filtered
    
    def get_stats(self, texts: List[str], sanitized_tokens: List[List[str]]) -> Dict:
        """
        Compute sanitization statistics for reporting.
        
        Args:
            texts: Original raw texts
            sanitized_tokens: Output from sanitize_batch
        
        Returns:
            Dictionary with coverage metrics
        """
        total_chars_raw = sum(len(t) for t in texts)
        total_tokens_raw = sum(len(t.split()) for t in texts)
        total_tokens_clean = sum(len(tokens) for tokens in sanitized_tokens)
        
        vocab_size_raw = len(set(token for text in texts for token in text.split()))
        vocab_size_clean = len(set(token for tokens in sanitized_tokens for token in tokens))
        
        return {
            'num_texts': len(texts),
            'total_chars_raw': total_chars_raw,
            'total_tokens_raw': total_tokens_raw,
            'total_tokens_clean': total_tokens_clean,
            'token_reduction_pct': 100 * (1 - total_tokens_clean / total_tokens_raw),
            'vocab_size_raw': vocab_size_raw,
            'vocab_size_clean': vocab_size_clean,
            'vocab_reduction_pct': 100 * (1 - vocab_size_clean / vocab_size_raw),
            'avg_tokens_per_text_raw': total_tokens_raw / len(texts),
            'avg_tokens_per_text_clean': total_tokens_clean / len(texts),
        }


def load_and_sanitize_items(input_path: str, output_path: str, 
                           build_vocab: bool = True,
                           correct_spelling: bool = True) -> Tuple[int, Dict]:
    """
    Load raw items from JSONL, sanitize, and save to interim.
    
    Args:
        input_path: Path to raw JSONL.gz (e.g., data/raw/compras_itens_contratacao/*.jsonl.gz)
        output_path: Path to save sanitized JSONL.gz (e.g., data/interim/items_sanitized.jsonl.gz)
        build_vocab: Whether to build vocabulary for spelling correction
        correct_spelling: Whether to apply spelling correction (requires build_vocab=True)
    
    Returns:
        Tuple of (num_items_processed, stats_dict)
    """
    import gzip
    import json
    from pathlib import Path
    
    # Initialize sanitizer
    sanitizer = TextSanitizer()
    
    # Load all texts
    print(f"Loading items from {input_path}...")
    items = []
    raw_texts = []
    
    # Os itens ficam em subdiretorios por classe CATMAT
    # (compras_itens_contratacao/classe_7510/2025-05.jsonl.gz), por isso a
    # busca e recursiva a partir de `input_path` -- e nao `.parent`.
    input_files = sorted(Path(input_path).rglob('*.jsonl.gz'))
    
    for file_path in tqdm(input_files, desc="Reading files"):
        with gzip.open(file_path, 'rt', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                # Extract description field.
                # ATENCAO: o payload real do Compras.gov.br usa
                # `descricaodetalhada` (tudo minusculo), nao `descricaoDetalhada`.
                # Os demais nomes ficam como fallback defensivo.
                desc = (item.get('descricaodetalhada')
                        or item.get('descricaoDetalhada')
                        or item.get('descricaoResumida')
                        or item.get('descricao')
                        or '')
                if desc:
                    # `descricao_bruta` e o nome canonico usado por todas as
                    # etapas seguintes (entities, units, build_features).
                    item['descricao_bruta'] = desc
                    items.append(item)
                    raw_texts.append(desc)
    
    print(f"Loaded {len(items)} items with descriptions")
    
    # Build vocabulary if requested
    if build_vocab and correct_spelling:
        sanitizer.build_vocabulary(raw_texts, min_freq=5)
    
    # Sanitize all texts
    print("Sanitizing texts...")
    sanitized_tokens = sanitizer.sanitize_batch(
        raw_texts, 
        correct_spelling=correct_spelling,
        batch_size=1000
    )
    
    # Add sanitized tokens back to items
    for item, tokens in zip(items, sanitized_tokens):
        item['tokens_limpos'] = tokens
    
    # Compute stats
    stats = sanitizer.get_stats(raw_texts, sanitized_tokens)
    
    # Save to output
    print(f"Saving sanitized items to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with gzip.open(output_path, 'wt', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Sanitization complete: {len(items)} items saved")
    print(f"  Token reduction: {stats['token_reduction_pct']:.1f}%")
    print(f"  Vocab reduction: {stats['vocab_reduction_pct']:.1f}%")
    
    return len(items), stats


if __name__ == '__main__':
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python sanitization.py <input_dir>")
        print("Example: python sanitization.py data/raw/compras_itens_contratacao/")
        sys.exit(1)
    
    input_dir = sys.argv[1]
    output_path = 'data/interim/items_sanitized.jsonl.gz'
    
    num_processed, stats = load_and_sanitize_items(
        input_path=input_dir,
        output_path=output_path,
        build_vocab=True,
        correct_spelling=True
    )
    
    print(f"\nSanitization stats:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
