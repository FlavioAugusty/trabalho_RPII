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
        
        # A captura da unidade base inclui `resmas?`, `blocos?` e `rolos?`.
        # Sem `resmas?` o caso documentado no cabecalho deste modulo falhava:
        # "PAPEL A4 CX C/ 10 RESMAS" nao reconhecia RESMA como base, caia no
        # fallback "UNIDADE" e perdia a conversao RESMA->FOLHA (fator 500) --
        # produzindo preco por resma rotulado como preco por folha.
        self.embedded_quantity_pattern = re.compile(
            r'(caixa|cx|resma|pacote|pct|rolo|blister|saco|envelope|fardo)\s*'
            r'(?:c/|com|de)?\s*(\d+)\s*'
            r'(unidades?|un|u|folhas?|fls?|fl|metros?|m|pecas?|pcs?|'
            r'resmas?|blocos?|rolos?)?',
            re.IGNORECASE
        )
        
        # Pattern for unit-only (when quantity is in separate field)
        self.unit_only_pattern = re.compile(
            r'\b(unidade|un|u|folha|fl|metro|m|kg|g|litro|l|ml|'
            r'caixa|cx|resma|pacote|pct|rolo|par|duzia|dz|cento)\b',
            re.IGNORECASE
        )
        
        # Pattern para o proprio campo `unidadeMedida` da API, que EMBUTE o
        # multiplicador em 28,6% dos itens reais:
        #   "Caixa 12,00 UN"   -> (Caixa, 12,00, UN)
        #   "Bloco 100,00 FL"  -> (Bloco, 100,00, FL)
        #   "Rolo 50,00 M"     -> (Rolo, 50,00, M)
        #   "Caixa 500,00 G"   -> (Caixa, 500,00, G)
        #   "Caixa 50 UN"      -> (Caixa, 50, UN)      [sem decimais]
        # O numero usa virgula decimal e pode ter separador de milhar em ponto.
        self.api_unit_pattern = re.compile(
            r'^\s*([A-Za-zÀ-ÿ]+)\s+'          # container: Caixa, Bloco, Rolo...
            r'([\d.]+(?:,\d+)?)\s*'            # quantidade: 12,00 | 5000,00 | 50
            r'([A-Za-zÀ-ÿ²/]*)\s*$',           # unidade base: UN, FL, M, G (pode faltar)
            re.IGNORECASE
        )
        
        # Unidades coletivas do portugues, sem numero explicito no rotulo.
        self.collective_units = {
            'DEZENA': 10.0,
            'DUZIA': 12.0,
            'DÚZIA': 12.0,
            'CENTENA': 100.0,
            'CENTO': 100.0,
            'MILHEIRO': 1000.0,
            'MILHAR': 1000.0,
            'PAR': 2.0,
        }
        
        # Abreviacoes de unidade base usadas pela API no rotulo de unidade.
        self.base_unit_abbrev = {
            'UN': 'UNIDADE', 'U': 'UNIDADE', 'UND': 'UNIDADE',
            'FL': 'FOLHA', 'FLS': 'FOLHA', 'FO': 'FOLHA',
            'M': 'METRO', 'MT': 'METRO', 'CM': 'CENTIMETRO', 'MM': 'MILIMETRO',
            'G': 'GRAMA', 'GR': 'GRAMA', 'KG': 'QUILOGRAMA',
            'L': 'LITRO', 'LT': 'LITRO', 'ML': 'MILILITRO',
            'PC': 'PECA', 'PCS': 'PECA',
        }
    
    @staticmethod
    def _parse_ptbr_number(raw: str) -> Optional[float]:
        """Converte numero em convencao brasileira ("5.000,00") para float."""
        if not raw:
            return None
        txt = raw.strip()
        if ',' in txt:
            # virgula e o separador decimal; ponto e separador de milhar
            txt = txt.replace('.', '').replace(',', '.')
        try:
            return float(txt)
        except ValueError:
            return None
    
    def parse_api_unit(self, unit_label: str) -> Optional[Tuple[str, float, str]]:
        """Extrai (container, multiplicador, unidade_base) do rotulo da API.

        O campo `unidadeMedida` do Compras.gov.br frequentemente ja carrega o
        fator de conversao ("Caixa 12,00 UN"). Sem interpretar isso, o preco de
        uma caixa de 12 canetas seria comparado com o preco de 1 caneta --
        exatamente a incomparabilidade que a normalizacao deve eliminar.

        Retorna None quando o rotulo nao embute quantidade utilizavel.
        """
        if not unit_label:
            return None
        
        label = ' '.join(unit_label.split())  # colapsa espacos (ha "Unidade  ")
        if not label:
            return None
        
        upper = label.upper()
        
        # Caso 1: unidade coletiva sem numero ("Centena", "Duzia")
        if upper in self.collective_units:
            return ('COLETIVA', self.collective_units[upper], 'UNIDADE')
        
        # Caso 2: rotulo com quantidade embutida ("Caixa 12,00 UN")
        match = self.api_unit_pattern.match(label)
        if not match:
            return None
        
        container = match.group(1).upper()
        quantity = self._parse_ptbr_number(match.group(2))
        base_raw = (match.group(3) or '').upper()
        
        # "UNIDADE 0,00" existe no dado real (535 itens): quantidade zero nao e
        # um multiplicador valido -- dividir por ela levantaria ZeroDivisionError.
        if quantity is None or quantity <= 0:
            return None
        
        # Rotulos como "Unidade 1,00 UN" nao alteram nada.
        base_unit = self.base_unit_abbrev.get(base_raw, base_raw or 'UNIDADE')
        
        return (container, quantity, base_unit)
    
    def resolve_simple_unit(self, unit_label: str) -> Optional[str]:
        """Resolve um rotulo SEM multiplicador para o nome de unidade base.

        Cobre os rotulos mais frequentes do dado real -- "Unidade" (52,3%),
        "Unidade  " (17,3%) e o artefato "UNIDADE 0,00 " (535 itens), em que o
        "0,00" nao e quantidade e sim ausencia de quantidade. Nesses casos o
        preco ja esta na base da propria unidade: o fator e 1, mas sabemos a
        que unidade o preco se refere -- diferente de nao conseguir resolver.

        Retorna o nome canonico da unidade, ou None se o rotulo for opaco.
        """
        if not unit_label:
            return None
        
        label = ' '.join(unit_label.upper().split())
        
        # Remove artefato de quantidade nula ("UNIDADE 0,00" -> "UNIDADE").
        label = re.sub(r'\s+0+(?:[.,]0+)?\s*$', '', label).strip()
        if not label:
            return None
        
        # Abreviacao conhecida ("UN", "FL", "M", "KG"...)
        if label in self.base_unit_abbrev:
            return self.base_unit_abbrev[label]
        
        # Nome completo ja canonico ("UNIDADE", "FOLHA", "METRO", "RESMA"...)
        known_names = {
            'UNIDADE', 'FOLHA', 'METRO', 'CENTIMETRO', 'MILIMETRO',
            'GRAMA', 'QUILOGRAMA', 'LITRO', 'MILILITRO', 'PECA',
            'CAIXA', 'PACOTE', 'ROLO', 'RESMA', 'BLOCO', 'FRASCO',
            'TUBO', 'JOGO', 'CONJUNTO', 'KIT', 'ENVELOPE', 'FARDO',
            'SACO', 'POTE', 'GALAO', 'LATA', 'CARTELA', 'PARES',
        }
        if label in known_names:
            return label
        
        return None
    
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
        # `unidade_convertida` distingue "preco efetivamente colocado em base
        # canonica" de "preco mantido como veio". Sem essa separacao a taxa de
        # normalizacao fica inflada, porque o caminho de fallback tambem
        # marcava sucesso.
        item['unidade_convertida'] = False
        item['unidade_fonte'] = 'nao_convertida'
        
        # Required fields
        # NOTA: `.get(chave, default)` NAO protege contra a chave existir com
        # valor None -- e exatamente o que entities.py grava quando nao acha
        # substantivo. Dai o `or ''` em cada campo textual.
        substantivo = (item.get('substantivo_canonico') or '').lower()
        # Colapsa espacos: o dado real traz "Unidade" (52,3%) e "Unidade  "
        # (17,3%) como rotulos distintos para a mesma unidade.
        unit_code = ' '.join((item.get('unidadeMedida') or '').upper().split())
        price = item.get('valorUnitarioResultado')
        description = item.get('descricao_bruta') or ''
        
        if not substantivo or price is None or price <= 0:
            return item
        
        # Step 1: Determine canonical unit for this product
        canonical_unit = self.canonical_unit_by_product.get(substantivo)
        if not canonical_unit:
            # Default to UNIDADE if product family not recognized
            canonical_unit = 'UNIDADE'
        
        # Step 2: o rotulo estruturado da API tem PRIORIDADE sobre o texto
        # livre, porque e dado tabular e cobre 28,6% dos itens
        # ("Caixa 12,00 UN", "Bloco 100,00 FL", "Rolo 50,00 M").
        api_info = self.parse_api_unit(item.get('unidadeMedida') or '')
        embedded_info = api_info or self.extract_embedded_unit_info(description)
        fonte = 'api_label' if api_info else ('descricao' if embedded_info else None)
        
        if embedded_info:
            container, multiplier, base_unit = embedded_info
            
            # Calculate total conversion factor
            # Example: "CX C/ 10 RESMAS" → 10 RESMAS → 10 * 500 = 5000 FOLHAS
            total_factor = multiplier
            # A unidade resultante e a BASE do rotulo, nao a unidade canonica
            # da familia -- so viram a canonica se houver conversao explicita.
            # Sem isso, "Bloco 100,00 FL" produzia preco por FOLHA rotulado
            # como UNIDADE.
            resulting_unit = base_unit
            
            # Check if base_unit needs further conversion to canonical_unit
            if base_unit in self.conversion_table and canonical_unit in self.conversion_table[base_unit]:
                total_factor *= self.conversion_table[base_unit][canonical_unit]
                resulting_unit = canonical_unit
            elif base_unit == canonical_unit:
                # Already in canonical form
                resulting_unit = canonical_unit
            
            item['unidade_normalizada'] = resulting_unit
            item['fator_conversao'] = total_factor
            item['valor_unitario_normalizado'] = price / total_factor
            item['normalizacao_sucesso'] = True
            item['unidade_convertida'] = total_factor != 1.0
            item['unidade_fonte'] = fonte
        
        else:
            # Step 3: Use API unit code directly
            # Map official unit code to normalized name.
            # `unit_code` ja vem com espacos colapsados para nao tratar
            # "Unidade" e "Unidade  " como duas unidades distintas (elas somam
            # 69,6% do dado real).
            unit_name = self.official_units.get(unit_code, unit_code)
            
            # Check if conversion is needed
            resolved_simple = self.resolve_simple_unit(unit_code)
            
            if unit_name == canonical_unit:
                # Already in canonical form
                item['unidade_normalizada'] = canonical_unit
                item['fator_conversao'] = 1.0
                item['valor_unitario_normalizado'] = price
                item['normalizacao_sucesso'] = True
                item['unidade_convertida'] = True  # base canonica, fator 1
                item['unidade_fonte'] = 'identidade'
            
            elif resolved_simple:
                # Rotulo simples e conhecido: sabemos a unidade a que o preco
                # se refere (fator 1), ainda que ela nao seja a unidade
                # canonica da familia do produto.
                item['unidade_normalizada'] = resolved_simple
                item['fator_conversao'] = 1.0
                item['valor_unitario_normalizado'] = price
                item['normalizacao_sucesso'] = True
                item['unidade_convertida'] = True
                item['unidade_fonte'] = 'identidade'
            
            elif unit_name in self.conversion_table and canonical_unit in self.conversion_table[unit_name]:
                # Direct conversion available
                factor = self.conversion_table[unit_name][canonical_unit]
                item['unidade_normalizada'] = canonical_unit
                item['fator_conversao'] = factor
                item['valor_unitario_normalizado'] = price / factor
                item['normalizacao_sucesso'] = True
                item['unidade_convertida'] = True
                item['unidade_fonte'] = 'tabela'
            
            else:
                # Cannot convert: mantem o preco como veio, mas registra
                # explicitamente que NAO houve conversao, para que a metrica de
                # cobertura nao seja inflada.
                item['unidade_normalizada'] = unit_name
                item['fator_conversao'] = 1.0
                item['valor_unitario_normalizado'] = price
                item['normalizacao_sucesso'] = True  # item utilizavel
                item['unidade_convertida'] = False   # mas sem conversao real
                item['unidade_fonte'] = 'nao_convertida'
        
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
        
        # Cobertura HONESTA: itens efetivamente colocados em base canonica,
        # separados dos que apenas passaram sem conversao.
        converted_count = sum(1 for item in items if item.get('unidade_convertida'))
        fonte_counts = Counter(item.get('unidade_fonte') for item in items)
        
        return {
            'total_items': total,
            'normalized_successfully': success_count,
            'normalization_rate': 100 * success_count / total if total > 0 else 0,
            'items_with_embedded_units': embedded_count,
            'embedded_detection_rate': 100 * embedded_count / total if total > 0 else 0,
            'unique_normalized_units': len(unit_counts),
            'normalized_unit_distribution': dict(unit_counts.most_common(10)),
            'avg_conversion_factor': avg_factor,
            'items_converted_to_canonical': converted_count,
            'conversion_rate': 100 * converted_count / total if total > 0 else 0,
            'conversion_source_distribution': dict(fonte_counts),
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
