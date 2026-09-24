"""
IPCA deflation module for price normalization.

Deflates nominal prices to a common base date using IPCA (Brazilian CPI) chain index.
This enables fair price comparison across different time periods by removing
inflation effects.

Formula:
    deflated_price = nominal_price × (base_index / period_index)

Where:
    - base_index: IPCA index at the chosen base date (e.g., April 2026)
    - period_index: IPCA index at the item's purchase date

The IPCA series from BCB API (series 433) provides monthly percentage variation,
which must be chained to create a level index:
    I_t = I_{t-1} × (1 + r_t / 100)
"""

import csv
import json
import gzip
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from collections import defaultdict


class IPCADeflator:
    """
    Deflates prices using IPCA chain index.
    """
    
    def __init__(self, base_month: str = '2026-04'):
        """
        Initialize deflator with a base month.
        
        Args:
            base_month: Reference month in YYYY-MM format (all prices normalized to this date)
        """
        self.base_month = base_month
        self.ipca_index: Dict[str, float] = {}  # {YYYY-MM: chain_index}
        self.base_index: Optional[float] = None
    
    def load_ipca_series(self, ipca_path: str):
        """
        Load IPCA series from BCB API data and build chain index.
        
        Args:
            ipca_path: Path to IPCA JSONL file (from scripts/download_ipca.py)
        
        Expected format per line:
            {
                "data": "01/04/2025",
                "valor": "0.38"  # Monthly percentage variation
            }
        """
        print(f"Loading IPCA series from {ipca_path}...")
        
        if not Path(ipca_path).exists():
            raise FileNotFoundError(f"IPCA file not found: {ipca_path}")
        
        # Load monthly variations
        variations = []
        
        # Handle both .jsonl and .jsonl.gz
        if ipca_path.endswith('.gz'):
            open_func = lambda p: gzip.open(p, 'rt', encoding='utf-8')
        else:
            open_func = lambda p: open(p, 'r', encoding='utf-8')
        
        # O downloader (src/sources/ipca.py) grava o CSV nativo do BCB/SGS:
        #     "data";"valor"
        #     "01/01/1980";"6,62"
        # (delimitador ';', campos entre aspas, virgula decimal).
        # O formato JSONL continua aceito para compatibilidade com fixtures
        # de teste e eventuais exports manuais.
        is_csv = ipca_path.endswith('.csv') or ipca_path.endswith('.csv.gz')
        
        with open_func(ipca_path) as f:
            if is_csv:
                reader = csv.DictReader(f, delimiter=';', quotechar='"')
                rows = (
                    {
                        'data': (row.get('data') or '').strip().strip('"'),
                        'valor': (row.get('valor') or '').strip().strip('"'),
                    }
                    for row in reader
                )
            else:
                rows = (json.loads(line) for line in f if line.strip())
            
            for entry in rows:
                date_str = entry.get('data', '')  # DD/MM/YYYY
                value_str = entry.get('valor', '0')
                
                if date_str and value_str:
                    # Parse date
                    date_obj = datetime.strptime(date_str, '%d/%m/%Y')
                    month_key = date_obj.strftime('%Y-%m')
                    
                    # Parse variation (handle decimal comma from BCB)
                    variation = float(value_str.replace(',', '.'))
                    
                    variations.append((month_key, variation))
        
        # Sort by date
        variations.sort(key=lambda x: x[0])
        
        # Build chain index (cumulative product)
        # Start with index = 1.0 at the first month
        chain_index = 1.0
        
        for month_key, variation_pct in variations:
            # Apply monthly variation: I_t = I_{t-1} × (1 + r_t / 100)
            chain_index *= (1 + variation_pct / 100)
            self.ipca_index[month_key] = chain_index
        
        # Set base index
        if self.base_month not in self.ipca_index:
            print(f"⚠️  Base month {self.base_month} not in IPCA series")
            print(f"   Available range: {min(self.ipca_index.keys())} to {max(self.ipca_index.keys())}")
            # Use latest available as fallback
            self.base_month = max(self.ipca_index.keys())
            print(f"   Using {self.base_month} as base instead")
        
        self.base_index = self.ipca_index[self.base_month]
        
        print(f"Loaded IPCA index for {len(self.ipca_index)} months")
        print(f"Base month: {self.base_month}, index = {self.base_index:.6f}")
        print(f"Date range: {min(self.ipca_index.keys())} to {max(self.ipca_index.keys())}")
    
    def deflate_price(self, nominal_price: float, month: str) -> Optional[float]:
        """
        Deflate a nominal price to base month.
        
        Args:
            nominal_price: Price in nominal reais at the given month
            month: Month in YYYY-MM format
        
        Returns:
            Deflated price (real reais at base month) or None if month not in index
        """
        if month not in self.ipca_index:
            return None
        
        period_index = self.ipca_index[month]
        deflated = nominal_price * (self.base_index / period_index)
        
        return deflated
    
    def deflate_item(self, item: Dict, date_field: str = 'data_homologacao',
                    price_field: str = 'valor_unitario_normalizado') -> Dict:
        """
        Deflate a single item's price.
        
        Args:
            item: Dictionary with date and price fields
            date_field: Name of field containing date (datetime string or YYYY-MM)
            price_field: Name of field containing price to deflate
        
        Returns:
            Item dict augmented with:
                - mes_deflacao: str (YYYY-MM used for deflation)
                - valor_deflacionado: float (deflated price)
                - deflacao_sucesso: bool
        """
        item['mes_deflacao'] = None
        item['valor_deflacionado'] = None
        item['deflacao_sucesso'] = False
        
        # Extract date
        date_value = item.get(date_field)
        if not date_value:
            return item
        
        # Parse to YYYY-MM format
        if isinstance(date_value, str):
            # Try common formats.
            # `%Y-%m-%d %H:%M:%S` (com espaco) e o formato real de
            # `dataResultado` no Compras.gov.br: "2025-06-27 00:00:00.0000000".
            # A fracao de 7 digitos e descartada pelo split('.') abaixo, pois
            # %f do strptime aceita no maximo 6.
            for fmt in ['%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S',
                        '%Y-%m-%d', '%Y-%m']:
                try:
                    date_obj = datetime.strptime(date_value.split('.')[0], fmt)
                    month_key = date_obj.strftime('%Y-%m')
                    break
                except ValueError:
                    continue
            else:
                # Could not parse
                return item
        else:
            # Assume already in YYYY-MM format
            month_key = str(date_value)[:7]
        
        # Extract price
        price = item.get(price_field)
        if price is None or price <= 0:
            return item
        
        # Deflate
        deflated = self.deflate_price(price, month_key)
        if deflated is not None:
            item['mes_deflacao'] = month_key
            item['valor_deflacionado'] = deflated
            item['deflacao_sucesso'] = True
        
        return item
    
    def deflate_batch(self, items: List[Dict], date_field: str = 'data_homologacao',
                     price_field: str = 'valor_unitario_normalizado') -> List[Dict]:
        """
        Deflate prices for a batch of items.
        
        Args:
            items: List of item dictionaries
            date_field: Name of date field
            price_field: Name of price field to deflate
        
        Returns:
            Items with deflation fields added
        """
        from tqdm import tqdm
        
        for item in tqdm(items, desc="Deflating prices"):
            self.deflate_item(item, date_field, price_field)
        
        return items
    
    def get_deflation_stats(self, items: List[Dict]) -> Dict:
        """
        Compute deflation statistics.
        
        Args:
            items: List of items after deflation
        
        Returns:
            Dictionary with coverage and adjustment metrics
        """
        total = len(items)
        success_count = sum(1 for item in items if item.get('deflacao_sucesso'))
        
        # Distribution by month
        month_counts = defaultdict(int)
        for item in items:
            month = item.get('mes_deflacao')
            if month:
                month_counts[month] += 1
        
        # Deflation factors (ratio of deflated/nominal)
        deflation_factors = []
        for item in items:
            if item.get('deflacao_sucesso'):
                nominal = item.get('valor_unitario_normalizado', 0)
                deflated = item.get('valor_deflacionado', 0)
                if nominal > 0:
                    factor = deflated / nominal
                    deflation_factors.append(factor)
        
        avg_factor = sum(deflation_factors) / len(deflation_factors) if deflation_factors else 1.0
        min_factor = min(deflation_factors) if deflation_factors else 1.0
        max_factor = max(deflation_factors) if deflation_factors else 1.0
        
        return {
            'total_items': total,
            'deflated_successfully': success_count,
            'deflation_rate': 100 * success_count / total if total > 0 else 0,
            'months_covered': len(month_counts),
            'month_distribution': dict(sorted(month_counts.items())[-12:]),  # Last 12 months
            'avg_deflation_factor': avg_factor,
            'min_deflation_factor': min_factor,
            'max_deflation_factor': max_factor,
            'base_month': self.base_month
        }


def load_and_deflate(input_path: str, output_path: str, ipca_path: str,
                    base_month: str = '2026-04') -> Tuple[int, Dict]:
    """
    Load unit-normalized items, deflate prices, and save.
    
    Args:
        input_path: Path to items_units_normalized.jsonl.gz
        output_path: Path to save items_normalized.jsonl.gz (final preprocessing output)
        ipca_path: Path to IPCA series data
        base_month: Base month for deflation (YYYY-MM)
    
    Returns:
        Tuple of (num_items_processed, stats_dict)
    """
    print(f"Loading items from {input_path}...")
    
    items = []
    with gzip.open(input_path, 'rt', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    
    print(f"Loaded {len(items)} items")
    
    # Initialize deflator
    deflator = IPCADeflator(base_month=base_month)
    deflator.load_ipca_series(ipca_path)
    
    # Deflate prices
    print("Deflating prices to base month...")
    # `dataResultado` e o nome real do campo no payload do Compras.gov.br
    # (confirmado contra o JSONL bruto). O antigo `dataResultadoCompra` nao
    # existe e fazia a deflacao falhar em 100% dos itens.
    items = deflator.deflate_batch(
        items,
        date_field='dataResultado',
        price_field='valor_unitario_normalizado'
    )
    
    # Compute stats
    stats = deflator.get_deflation_stats(items)
    
    # Filter: keep only successfully deflated items
    items_filtered = [
        item for item in items
        if item.get('deflacao_sucesso')
        and item.get('valor_deflacionado') is not None
        and item.get('valor_deflacionado') > 0
    ]
    
    stats['items_after_filter'] = len(items_filtered)
    stats['filter_rate'] = 100 * len(items_filtered) / len(items) if items else 0
    
    # Save deflated items
    print(f"Saving {len(items_filtered)} deflated items to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with gzip.open(output_path, 'wt', encoding='utf-8') as f:
        for item in items_filtered:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    print(f"✓ Deflation complete: {len(items_filtered)} items saved")
    print(f"  Deflation success rate: {stats['deflation_rate']:.1f}%")
    print(f"  Base month: {stats['base_month']}")
    print(f"  Avg deflation factor: {stats['avg_deflation_factor']:.4f}")
    print(f"  Filter rate: {stats['filter_rate']:.1f}%")
    
    return len(items_filtered), stats


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python deflation.py <input_units_jsonl.gz> <ipca_jsonl> [base_month]")
        print("Example: python deflation.py data/interim/items_units_normalized.jsonl.gz data/raw/ipca/ipca.jsonl 2026-04")
        sys.exit(1)
    
    input_path = sys.argv[1]
    ipca_path = sys.argv[2]
    base_month = sys.argv[3] if len(sys.argv) > 3 else '2026-04'
    output_path = 'data/interim/items_normalized.jsonl.gz'
    
    num_processed, stats = load_and_deflate(input_path, output_path, ipca_path, base_month)
    
    print(f"\nDeflation stats:")
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}:")
            for k, v in value.items():
                print(f"    {k}: {v}")
        else:
            print(f"  {key}: {value}")
