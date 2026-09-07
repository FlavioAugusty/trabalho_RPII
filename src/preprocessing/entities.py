"""
Entity extraction and technical specifications module.

Extracts structured information from unstructured procurement descriptions:
- substantivo_canonico: Core noun (the object being purchased)
- especificacao_tecnica: Technical attributes as structured JSON
  (formato, cor, material, dimensoes, acondicionamento, etc.)

Uses combination of:
- spaCy NER (Named Entity Recognition)
- Custom regex patterns for procurement domain
- Heuristic rules based on token patterns

Example:
    Input:  "PAPEL CARBONO A4 PRETO CX C/ 100 FOLHAS"
    Output: {
        "substantivo_canonico": "papel",
        "especificacao_tecnica": {
            "tipo": "carbono",
            "formato": "a4",
            "cor": "preto",
            "acondicionamento": "caixa 100 folhas"
        }
    }
"""

import re
from typing import Dict, List, Optional, Tuple
import spacy
from collections import defaultdict


class EntityExtractor:
    """
    Extracts canonical nouns and technical specifications from descriptions.
    """
    
    def __init__(self, spacy_model: str = 'pt_core_news_sm'):
        """
        Initialize extractor with spaCy NER model.
        
        Args:
            spacy_model: spaCy Portuguese model (with NER support)
        """
        try:
            self.nlp = spacy.load(spacy_model)
        except OSError:
            print(f"Downloading spaCy model '{spacy_model}'...")
            import subprocess
            subprocess.run(['python', '-m', 'spacy', 'download', spacy_model], check=True)
            self.nlp = spacy.load(spacy_model)
        
        self.nlp.max_length = 2_000_000
        
        # Compile regex patterns for common attributes
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for technical specifications."""
        
        # Formato/tamanho patterns (A4, A3, oficio, carta, etc.)
        self.formato_pattern = re.compile(
            r'\b(a[0-9]|oficio|carta|extra|tabloid|a4|a3|a5)\b',
            re.IGNORECASE
        )
        
        # Cor patterns
        self.cor_pattern = re.compile(
            r'\b(branco|preto|azul|vermelho|verde|amarelo|cinza|laranja|'
            r'rosa|roxo|marrom|bege|transparente|incolor|colorido|pardo)\b',
            re.IGNORECASE
        )
        
        # Material patterns
        self.material_pattern = re.compile(
            r'\b(papel|plastico|metal|madeira|acrilico|vidro|tecido|couro|'
            r'borracha|latex|pvc|papelao|kraft|sulfite|carbono|reciclado)\b',
            re.IGNORECASE
        )
        
        # Dimensões patterns (comprimento x largura x altura)
        self.dimensoes_pattern = re.compile(
            r'(\d+(?:[,.]\d+)?)\s*x\s*(\d+(?:[,.]\d+)?)'
            r'(?:\s*x\s*(\d+(?:[,.]\d+)?))?\s*(cm|mm|m|pol)?',
            re.IGNORECASE
        )
        
        # Gramatura/peso (75g, 80g/m2, etc.)
        self.gramatura_pattern = re.compile(
            r'(\d+)\s*g(?:/m[²2])?',
            re.IGNORECASE
        )
        
        # Acondicionamento/embalagem (caixa com X, resma, pacote, etc.)
        self.acondicionamento_pattern = re.compile(
            r'(caixa|cx|resma|pacote|pct|unidade|un|rolo|blister|envelope|saco)\s*'
            r'(?:c/|com)?\s*(\d+)?\s*(unidades|un|fls|folhas|metros|m)?',
            re.IGNORECASE
        )
        
        # Capacidade/volume
        self.capacidade_pattern = re.compile(
            r'(\d+(?:[,.]\d+)?)\s*(ml|litros?|l|cc)',
            re.IGNORECASE
        )
        
        # Número/modelo
        self.numero_pattern = re.compile(
            r'\bn[º°]?\s*(\d+(?:/\d+)?)\b',
            re.IGNORECASE
        )
    
    def extract(self, text: str, tokens_limpos: Optional[List[str]] = None) -> Dict:
        """
        Extract canonical noun and technical specifications.
        
        Args:
            text: Original description text
            tokens_limpos: Pre-sanitized tokens (optional, for efficiency)
        
        Returns:
            Dictionary with:
                - substantivo_canonico: str (main noun)
                - especificacao_tecnica: dict (structured attributes)
        """
        if not text:
            return {
                'substantivo_canonico': None,
                'especificacao_tecnica': {}
            }
        
        # Extract canonical noun
        substantivo = self._extract_canonical_noun(text, tokens_limpos)
        
        # Extract technical specifications
        specs = self._extract_specifications(text)
        
        return {
            'substantivo_canonico': substantivo,
            'especificacao_tecnica': specs
        }
    
    def _extract_canonical_noun(self, text: str, tokens_limpos: Optional[List[str]] = None) -> Optional[str]:
        """
        Extract the canonical noun (core object being purchased).
        
        Strategy:
        1. Use spaCy to identify nouns
        2. Prefer first noun (usually the main object)
        3. Filter out generic terms (unidade, item, etc.)
        4. Fallback to first token if no noun found
        
        Args:
            text: Original text
            tokens_limpos: Pre-sanitized tokens
        
        Returns:
            Canonical noun (lowercase) or None
        """
        # Process with spaCy
        doc = self.nlp(text.lower())
        
        # Generic terms to skip
        generic_terms = {
            'item', 'unidade', 'produto', 'material', 'objeto',
            'peca', 'artigo', 'tipo', 'modelo', 'marca'
        }
        
        # Extract nouns (POS tag NOUN)
        nouns = [token.lemma_ for token in doc if token.pos_ == 'NOUN']
        
        # Find first non-generic noun
        for noun in nouns:
            if noun not in generic_terms and len(noun) > 2:
                return noun
        
        # Fallback: use first token from sanitized list
        if tokens_limpos and len(tokens_limpos) > 0:
            first_token = tokens_limpos[0]
            if first_token not in generic_terms and len(first_token) > 2:
                return first_token
        
        # Last resort: first word from original text
        words = text.lower().split()
        if words:
            return words[0]
        
        return None
    
    def _extract_specifications(self, text: str) -> Dict:
        """
        Extract technical specifications using regex patterns.
        
        Args:
            text: Original description text
        
        Returns:
            Dictionary with extracted attributes (only non-null values)
        """
        specs = {}
        
        # Formato
        formato_match = self.formato_pattern.search(text)
        if formato_match:
            specs['formato'] = formato_match.group(1).upper()
        
        # Cor
        cor_matches = self.cor_pattern.findall(text)
        if cor_matches:
            # Take first color mentioned
            specs['cor'] = cor_matches[0].lower()
        
        # Material
        material_matches = self.material_pattern.findall(text)
        if material_matches:
            # Could be multiple materials, take first non-generic one
            for mat in material_matches:
                if mat.lower() not in ['papel', 'plastico', 'metal']:
                    specs['material'] = mat.lower()
                    break
            if 'material' not in specs and material_matches:
                specs['material'] = material_matches[0].lower()
        
        # Dimensões
        dim_match = self.dimensoes_pattern.search(text)
        if dim_match:
            dim_str = 'x'.join(filter(None, dim_match.groups()[:3]))
            if dim_match.group(4):
                dim_str += dim_match.group(4).lower()
            specs['dimensoes'] = dim_str
        
        # Gramatura
        gram_match = self.gramatura_pattern.search(text)
        if gram_match:
            specs['gramatura'] = f"{gram_match.group(1)}g"
        
        # Acondicionamento
        acond_match = self.acondicionamento_pattern.search(text)
        if acond_match:
            emb_tipo = acond_match.group(1).lower()
            emb_qtd = acond_match.group(2)
            emb_unid = acond_match.group(3)
            
            acond_str = emb_tipo
            if emb_qtd:
                acond_str += f" {emb_qtd}"
                if emb_unid:
                    acond_str += f" {emb_unid.lower()}"
            specs['acondicionamento'] = acond_str
        
        # Capacidade
        cap_match = self.capacidade_pattern.search(text)
        if cap_match:
            specs['capacidade'] = f"{cap_match.group(1)}{cap_match.group(2).lower()}"
        
        # Número/modelo
        num_match = self.numero_pattern.search(text)
        if num_match:
            specs['numero'] = num_match.group(1)
        
        # Detect "tipo" (subcategory) - heuristic: word immediately after canonical noun
        # Example: "PAPEL SULFITE" → tipo=sulfite, "CANETA ESFEROGRÁFICA" → tipo=esferografica
        tipo_match = re.search(
            r'^(\w+)\s+(\w+)',
            text.lower()
        )
        if tipo_match:
            potential_tipo = tipo_match.group(2)
            # Only set if it's not already captured in other specs
            if potential_tipo not in specs.values() and len(potential_tipo) > 3:
                # Don't set if it's a color, format, or material
                if (potential_tipo not in [specs.get('cor'), specs.get('formato'), specs.get('material')]
                    and not self.cor_pattern.match(potential_tipo)
                    and not self.formato_pattern.match(potential_tipo)):
                    specs['tipo'] = potential_tipo
        
        return specs
    
    def extract_batch(self, items: List[Dict], text_field: str = 'descricao_bruta',
                     tokens_field: str = 'tokens_limpos') -> List[Dict]:
        """
        Extract entities from a batch of items.
        
        Args:
            items: List of item dictionaries
            text_field: Key for description text
            tokens_field: Key for sanitized tokens (optional)
        
        Returns:
            Items with added 'substantivo_canonico' and 'especificacao_tecnica' fields
        """
        from tqdm import tqdm
        
        for item in tqdm(items, desc="Extracting entities"):
            text = item.get(text_field, '')
            tokens = item.get(tokens_field, None)
            
            extracted = self.extract(text, tokens)
            item['substantivo_canonico'] = extracted['substantivo_canonico']
            item['especificacao_tecnica'] = extracted['especificacao_tecnica']
        
        return items


def load_and_extract_entities(input_path: str, output_path: str) -> Tuple[int, Dict]:
    """
    Load sanitized items, extract entities, and save enriched data.
    
    Args:
        input_path: Path to sanitized JSONL.gz (from Task 2)
        output_path: Path to save entity-enriched JSONL.gz
    
    Returns:
        Tuple of (num_items_processed, extraction_stats)
    """
    import gzip
    import json
    from pathlib import Path
    from collections import Counter
    
    print(f"Loading sanitized items from {input_path}...")
    
    items = []
    with gzip.open(input_path, 'rt', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    
    print(f"Loaded {len(items)} items")
    
    # Initialize extractor
    extractor = EntityExtractor()
    
    # Extract entities
    print("Extracting entities and technical specifications...")
    items = extractor.extract_batch(items)
    
    # Compute statistics
    substantivos = [item['substantivo_canonico'] for item in items if item.get('substantivo_canonico')]
    substantivo_counts = Counter(substantivos)
    
    num_with_noun = len(substantivos)
    num_with_specs = sum(1 for item in items if item.get('especificacao_tecnica'))
    
    # Spec coverage by attribute
    spec_coverage = defaultdict(int)
    for item in items:
        specs = item.get('especificacao_tecnica', {})
        for key in specs:
            spec_coverage[key] += 1
    
    stats = {
        'num_items': len(items),
        'num_with_canonical_noun': num_with_noun,
        'pct_with_canonical_noun': 100 * num_with_noun / len(items),
        'num_with_specs': num_with_specs,
        'pct_with_specs': 100 * num_with_specs / len(items),
        'unique_canonical_nouns': len(substantivo_counts),
        'top_10_nouns': substantivo_counts.most_common(10),
        'spec_attribute_coverage': dict(spec_coverage)
    }
    
    # Save enriched items
    print(f"Saving entity-enriched items to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with gzip.open(output_path, 'wt', encoding='utf-8') as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Entity extraction complete: {len(items)} items saved")
    print(f"  Canonical noun coverage: {stats['pct_with_canonical_noun']:.1f}%")
    print(f"  Spec coverage: {stats['pct_with_specs']:.1f}%")
    print(f"  Unique nouns: {stats['unique_canonical_nouns']}")
    
    return len(items), stats


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python entities.py <input_sanitized_jsonl.gz>")
        print("Example: python entities.py data/interim/items_sanitized.jsonl.gz")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = 'data/interim/items_entities.jsonl.gz'
    
    num_processed, stats = load_and_extract_entities(input_path, output_path)
    
    print(f"\nExtraction stats:")
    print(f"  Top 10 canonical nouns:")
    for noun, count in stats['top_10_nouns']:
        print(f"    {noun}: {count}")
    
    print(f"\n  Spec attribute coverage:")
    for attr, count in sorted(stats['spec_attribute_coverage'].items(), key=lambda x: -x[1]):
        pct = 100 * count / stats['num_items']
        print(f"    {attr}: {count} ({pct:.1f}%)")
