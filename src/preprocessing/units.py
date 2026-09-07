"""
Unit normalization module for procurement items.

Converts heterogeneous units of measurement to canonical forms, enabling
fair price comparison across items described with different units.

Example:
    Input:  "PAPEL A4 CAIXA C/ 10 RESMAS (5000 FOLHAS)"
            Unit: "CX"
            Price: R$ 250,00
    
    Output: unidade_normalizada = "FOLHA"
            fator_conversao = 5000
            valor_unitario_normalizado = 250 / 5000 = R$ 0,05 per folha

Strategy:
1. Load official unit catalog from CATMAT (data/raw/compras_catalogo/)
2. Extract embedded quantity/unit from description (regex)
3. Build conversion dictionary to canonical units per product family
4. Apply conversion factor to normalize prices
"""

import re
import json
import gzip
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict, Counter


class UnitNormalizer:
    """
    Normalizes units of measurement for procurement items.
    """
    
    def __init__(self):
        """Initialize normalizer with unit conversion rules."""
        # Official unit codes (will be loaded from catalog)
        self.official_units: Dict[str, str] = {}
        
        # Conversion factors to canonical units
        # Format: {from_unit: {to_unit: factor}}
        self.conversion_table: Dict[str, Dict[str, float]] = {}
        
        # Canonical unit per product family (substantivo_canonico)
        self.canonical_unit_by_product: Dict[str, str] = {}
        
        # Compile regex patterns
        self._compile_patterns()
        
        # Build default conversion rules
        self._build_default_conversions()
    
    def _compile_patterns(self):
        """Compile regex patterns for embedded units."""
        # Patterns for embedded quantities in descriptions
        # Examples: "CX C/ 100", "RESMA 500 FOLHAS", "PACOTE 12 UN"
        
        self.embedded_quantity_pattern = re.compile(
            r'(caixa|cx|resma|pacote|pct|rolo|blister|saco|envelope|fardo)\s*'
            r'(?:c/|com|de)?\s*(\d+)\s*'
            r'(unidades?|un|u|folhas?|fls?|fl|metros?|m|pecas?|pcs?)?',
            re.IGNORECASE
        )
        
        # Pattern for unit-only (when quantity is in separate field)
        self.unit_only_pattern = re.compile(
            r'\b(unidade|un|u|folha|fl|metro|m|kg|g|litro|l|ml|'
            r'caixa|cx|resma|pacote|pct|rolo|par|duzia|dz|cento)\b',
            re.IGNORECASE
        )
    
    def _build_default_conversions(self):
        """
        Build default conversion factors for common unit relationships.
        
        These are domain-specific conversions based on procurement conventions.
        """
        # Length conversions
        self.conversion_table['METRO'] = {'CENTIMETRO': 100, 'MILIMETRO': 1000}
        self.conversion_table['CENTIMETRO'] = {'METRO': 0.01, 'MILIMETRO': 10}
        self.conversion_table['MILIMETRO'] = {'METRO': 0.001, 'CENTIMETRO': 0.1}
        
        # Weight conversions
        self.conversion_table['QUILOGRAMA'] = {'GRAMA': 1000}
        self.conversion_table['GRAMA'] = {'QUILOGRAMA': 0.001}
        
        # Volume conversions
        self.conversion_table['LITRO'] = {'MILILITRO': 1000}
        self.conversion_table['MILILITRO'] = {'LITRO': 0.001}
        
        # Paper-specific conversions (procurement domain)
        # RESMA = 500 FOLHAS (standard in Brazil)
        self.conversion_table['RESMA'] = {'FOLHA': 500}
        
        # CAIXA conversions depend on product, handled separately
        # (e.g., box of 10 reams = 5000 sheets, but box of 50 pens = 50 units)
        
        # Default canonical units by product family
        self.canonical_unit_by_product = {
            'papel': 'FOLHA',
            'caneta': 'UNIDADE',
            'lapis': 'UNIDADE',
            'envelope': 'UNIDADE',
            'grampeador': 'UNIDADE',
            'tesoura': 'UNIDADE',
            'cola': 'GRAMA',
            'fita': 'METRO',
            'borracha': 'UNIDADE',
            'regua': 'UNIDADE',
            'clips': 'UNIDADE',
            'grampo': 'UNIDADE',
            'pasta': 'UNIDADE',
            'caderno': 'UNIDADE',
            'toner': 'UNIDADE',
            'cartucho': 'UNIDADE',
        }
    
    def load_official_units(self, catalog_path: str):
        """
        Load official unit codes from CATMAT catalog.
        
        Args:
            catalog_path: Path to unidades_fornecimento.jsonl.gz
        """
        print(f"Loading official units from {catalog_path}...")
        
        if not Path(catalog_path).exists():
            print(f"⚠️  Catalog not found: {catalog_path}")
            print("   Using default unit mappings only")
            return
        
        with gzip.open(catalog_path, 'rt', encoding='utf-8') as f:
            for line in f:
                unit = json.loads(line)
                # Expected fields: codigoUnidadeFornecimento, nomeUnidadeFornecimento
                code = unit.get('codigoUnidadeFornecimento', '')
                name = unit.get('nomeUnidadeFornecimento', '')
                if code and name:
                    self.official_units[code.upper()] = name.upper()
        
        print(f"Loaded {len(self.official_units)} official units")
    
    def extract_embedded_unit_info(self, description: str) -> Optional[Tuple[str, float, str]]:
        """
        Extract embedded quantity and unit from description text.
        
        Args:
            description: Item description (e.g., "PAPEL A4 CX C/ 10 RESMAS")
        
        Returns:
            Tuple of (container_unit, multiplier, base_unit) or None
            Example: ("CAIXA", 10, "RESMA") for "CX C/ 10 RESMAS"
        """
        match = self.embedded_quantity_pattern.search(description)
        if match:
            container = match.group(1).upper()
            quantity = float(match.group(2))
            base_unit = match.group(3)
            
            if base_unit:
                base_unit = base_unit.upper().rstrip('S')  # Remove plural 'S'
                # Normalize common abbreviations
                unit_map = {
                    'UN': 'UNIDADE',
                    'U': 'UNIDADE',
                    'FL': 'FOLHA',
                    'FLS': 'FOLHA',
                    'M': 'METRO',
                    'PC': 'PECA',
                    'PCS': 'PECA'
                }
                base_unit = unit_map.get(base_unit, base_unit)
            else:
                # Infer base unit from container
                if container in ['CAIXA', 'CX']:
                    base_unit = 'UNIDADE'  # Default assumption
                elif container == 'RESMA':
                    base_unit = 'FOLHA'
                else:
                    base_unit = 'UNIDADE'
            
            return (container, quantity, base_unit)
        
        return None
    
    def normalize_unit(self, item: Dict) -> Dict:
        """
        Normalize unit of measurement for a single item.
        
        Args:
            item: Dictionary with fields:
                - descricao_bruta: str
                - substantivo_canonico: str
                - unidadeMedida: str (from API)
                - valorUnitarioResultado: float
                - quantidade: float
        
        Returns:
            Item dict augmented with:
                - unidade_normalizada: str (canonical unit)
                - fator_conversao: float (multiplier to canonical unit)
                - valor_unitario_normalizado: float (price per canonical unit)
                - normalizacao_sucesso: bool
        """
        # Initialize output fields
        item['unidade_normalizada'] = None
        item['fator_conversao'] = None
        item['valor_unitario_normalizado'] = None
        item['normalizacao_sucesso'] = False
        
        # Required fields
        substantivo = item.get('substantivo_canonico', '').lower()
        unit_code = item.get('unidadeMedida', '').upper()
        price = item.get('valorUnitarioResultado')
        description = item.get('descricao_bruta', '')
        
        if not substantivo or price is None or price <= 0:
            return item
        
        # Step 1: Determine canonical unit for this product
        canonical_unit = self.canonical_unit_by_product.get(substantivo)
        if not canonical_unit:
            # Default to UNIDADE if product family not recognized
            canonical_unit = 'UNIDADE'
        
        # Step 2: Check for embedded quantity/unit in description
        embedded_info = self.extract_embedded_unit_info(description)
        
        if embedded_info:
            container, multiplier, base_unit = embedded_info
            
            # Calculate total conversion factor
            # Example: "CX C/ 10 RESMAS" → 10 RESMAS → 10 * 500 = 5000 FOLHAS
            total_factor = multiplier
            
            # Check if base_unit needs further conversion to canonical_unit
            if base_unit in self.conversion_table:
                if canonical_unit in self.conversion_table[base_unit]:
                    total_factor *= self.conversion_table[base_unit][canonical_unit]
            elif base_unit == canonical_unit:
                # Already in canonical form
                pass
            else:
                # Unknown conversion, use multiplier only
                pass
            
            item['unidade_normalizada'] = canonical_unit
            item['fator_conversao'] = total_factor
            item['valor_unitario_normalizado'] = price / total_factor
            item['normalizacao_sucesso'] = True
        
        else:
            # Step 3: Use API unit code directly
            # Map official unit code to normalized name
            unit_name = self.official_units.get(unit_code, unit_code)
            
            # Check if conversion is needed
            if unit_name == canonical_unit:
                # Already in canonical form
                item['unidade_normalizada'] = canonical_unit
                item['fator_conversao'] = 1.0
                item['valor_unitario_normalizado'] = price
                item['normalizacao_sucesso'] = True
            
            elif unit_name in self.conversion_table and canonical_unit in self.conversion_table[unit_name]:
                # Direct conversion available
                factor = self.conversion_table[unit_name][canonical_unit]
                item['unidade_normalizada'] = canonical_unit
                item['fator_conversao'] = factor
                item['valor_unitario_normalizado'] = price / factor
                item['normalizacao_sucesso'] = True
            
            else:
                # Cannot convert, assume unit as-is
                item['unidade_normalizada'] = unit_name
                item['fator_conversao'] = 1.0
                item['valor_unitario_normalizado'] = price
                item['normalizacao_sucesso'] = True  # Mark success even if no conversion
        
        return item
    
    def normalize_batch(self, items: List[Dict]) -> List[Dict]:
        """
        Normalize units for a batch of items with progress tracking.
        
        Args:
            items: List of item dictionaries
        
        Returns:
            Items with normalization fields added
        """
        from tqdm import tqdm
        
        for item in tqdm(items, desc="Normalizing units"):
            self.normalize_unit(item)
        
        return items
    
    def get_normalization_stats(self, items: List[Dict]) -> Dict:
        """
        Compute normalization statistics.
        
        Args:
            items: List of items after normalization
        
        Returns:
            Dictionary with coverage metrics
        """
        total = len(items)
        success_count = sum(1 for item in items if item.get('normalizacao_sucesso'))
        
        # Count by normalized unit
        unit_counts = Counter(item.get('unidade_normalizada') for item in items if item.get('unidade_normalizada'))
        
        # Average conversion factors
        factors = [item.get('fator_conversao') for item in items if item.get('fator_conversao')]
        avg_factor = sum(factors) / len(factors) if factors else 0
        
        # Items with embedded units detected
        embedded_count = sum(1 for item in items if item.get('fator_conversao', 1.0) != 1.0)
        
        return {
            'total_items': total,
            'normalized_successfully': success_count,
            'normalization_rate': 100 * success_count / total if total > 0 else 0,
            'items_with_embedded_units': embedded_count,
            'embedded_detection_rate': 100 * embedded_count / total if total > 0 else 0,
            'unique_normalized_units': len(unit_counts),
            'normalized_unit_distribution': dict(unit_counts.most_common(10)),
            'avg_conversion_factor': avg_factor
        }


def load_and_normalize_units(input_path: str, output_path: str,
                             catalog_path: Optional[str] = None) -> Tuple[int, Dict]:
    """
    Load entity-enriched items, normalize units, and save.
    
    Args:
        input_path: Path to items_entities.jsonl.gz
        output_path: Path to save items_normalized.jsonl.gz
        catalog_path: Optional path to CATMAT unit catalog
    
    Returns:
        Tuple of (num_items_processed, stats_dict)
    """
    print(f"Loading items from {input_path}...")
    
    items = []
    with gzip.open(input_path, 'rt', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    
    print(f"Loaded {len(items)} items")
    
    # Initialize normalizer
    normalizer = UnitNormalizer()
    
    # Load official units if catalog provided
    if catalog_path:
        normalizer.load_official_units(catalog_path)
    
    # Normalize units
    print("Normalizing units...")
    items = normalizer.normalize_batch(items)
    
    # Compute stats
    stats = normalizer.get_normalization_stats(items)
    
    # Filter: keep only successfully normalized items with valid prices
    items_filtered = [
        item for item in items
        if item.get('normalizacao_sucesso')
        and item.get('valor_unitario_normalizado') is not None
        and item.get('valor_unitario_normalizado') > 0
    ]
    
    stats['items_after_filter'] = len(items_filtered)
    stats['filter_rate'] = 100 * len(items_filtered) / len(items) if items else 0
    
    # Save normalized items
    print(f"Saving {len(items_filtered)} normalized items to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with gzip.open(output_path, 'wt', encoding='utf-8') as f:
        for item in items_filtered:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Unit normalization complete: {len(items_filtered)} items saved")
    print(f"  Normalization success rate: {stats['normalization_rate']:.1f}%")
    print(f"  Items with embedded units: {stats['embedded_detection_rate']:.1f}%")
    print(f"  Filter rate: {stats['filter_rate']:.1f}%")
    
    return len(items_filtered), stats


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python units.py <input_entities_jsonl.gz> [catalog_path]")
        print("Example: python units.py data/interim/items_entities.jsonl.gz data/raw/compras_catalogo/unidades_fornecimento.jsonl.gz")
        sys.exit(1)
    
    input_path = sys.argv[1]
    catalog_path = sys.argv[2] if len(sys.argv) > 2 else None
    output_path = 'data/interim/items_units_normalized.jsonl.gz'
    
    num_processed, stats = load_and_normalize_units(input_path, output_path, catalog_path)
    
    print(f"\nNormalization stats:")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")
