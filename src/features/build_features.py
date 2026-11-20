"""
Feature engineering pipeline for overpricing detection.

Constructs complete feature set from preprocessed items (Table 1 from paper):
- Text features: tokens_limpos, substantivo_canonico, especificacao_tecnica
- Numerical features: quantidade_contratada, valor_unitario_normalizado
- Categorical features: codigo_catmat, identificador_orgao
- Temporal features: mes_homologacao, quarter, year
- Target variable: log(1 + valor_unitario_normalizado)

Applies temporal partitioning for train/val/test splits to prevent data leakage.
"""

import json
import gzip
import uuid
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import numpy as np
from collections import Counter, defaultdict

from preprocessing.catmat_template import coletar_chaves, parse_template


def load_uasg_uf(path: str = 'data/raw/compras_catalogo/uasg.jsonl.gz') -> Dict[str, str]:
    """Mapa codigoUasg -> siglaUf, a partir do cadastro de UASGs."""
    p = Path(path)
    if not p.exists():
        print(f"  (cadastro de UASG ausente em {path}: UF ficara vazia)")
        return {}
    mapa = {}
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('codigoUasg') and r.get('siglaUf'):
                mapa[str(r['codigoUasg']).zfill(6)] = r['siglaUf']
    return mapa


def load_catalogo_descricoes(
        path: str = 'data/raw/compras_catalogo/item_material_escritorio.jsonl.gz'
) -> Dict[str, str]:
    """Mapa codigo do item de catalogo -> descricao OFICIAL do CATMAT.

    A descricao do catalogo sempre segue o template "CHAVE: VALOR"; a da
    compra, na maioria das vezes, traz os mesmos pares sem os dois-pontos.
    Por isso a especificacao tecnica e lida preferencialmente daqui.
    """
    p = Path(path)
    if not p.exists():
        print(f"  (catalogo CATMAT ausente em {path}: atributos so da descricao da compra)")
        return {}
    mapa = {}
    with gzip.open(p, 'rt', encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('codigoItem') and r.get('descricaoItem'):
                mapa[str(r['codigoItem'])] = r['descricaoItem']
    return mapa


def _s(value, maxlen: int) -> str:
    """Coerce a raw API value to a truncated string.

    A API do Compras.gov.br devolve varios campos "de codigo" como INTEIRO
    (codigoClasse=7510, codItemCatalogo=428150) e outros como None. Fatiar
    esses valores diretamente levanta TypeError, por isso toda conversao
    para coluna textual passa por aqui.
    """
    if value is None:
        return ''
    return str(value)[:maxlen]


class FeatureBuilder:
    """
    Builds complete feature set and applies temporal partitioning.
    """
    
    def __init__(self, train_months: Tuple[str, str],
                 val_months: Tuple[str, str],
                 test_months: Tuple[str, str],
                 uasg_uf: Optional[Dict[str, str]] = None,
                 catalogo: Optional[Dict[str, str]] = None,
                 chaves_template: Optional[List[str]] = None):
        """
        Initialize feature builder with partition boundaries.
        
        Args:
            train_months: (start, end) months for training (inclusive)
            val_months: (start, end) months for validation
            test_months: (start, end) months for test
            
        Example:
            train_months = ('2025-05', '2026-01')
            val_months = ('2026-02', '2026-03')
            test_months = ('2026-04', '2026-04')
        """
        self.train_months = train_months
        self.val_months = val_months
        self.test_months = test_months
        # codigo da UASG -> sigla da UF (cadastro baixado por
        # scripts/download_compras_catalogo.py). Opcional.
        self.uasg_uf = uasg_uf
        # codItemCatalogo -> descricao oficial; vocabulario de chaves CATMAT
        self.catalogo = catalogo or {}
        self.chaves_template = chaves_template
    
    def _assign_partition(self, month: str) -> Optional[str]:
        """
        Assign item to partition based on month.
        
        Args:
            month: Month in YYYY-MM format
        
        Returns:
            'train', 'val', 'test', or None if outside all ranges
        """
        if self.train_months[0] <= month <= self.train_months[1]:
            return 'train'
        elif self.val_months[0] <= month <= self.val_months[1]:
            return 'val'
        elif self.test_months[0] <= month <= self.test_months[1]:
            return 'test'
        else:
            return None
    
    def build_features(self, item: Dict) -> Optional[Dict]:
        """
        Build complete feature set for a single item.
        
        Args:
            item: Preprocessed item dictionary
        
        Returns:
            Feature dictionary ready for database insertion, or None if invalid
        """
        # Extract required fields
        valor_deflacionado = item.get('valor_deflacionado')
        mes_deflacao = item.get('mes_deflacao')
        
        if valor_deflacionado is None or valor_deflacionado <= 0:
            return None
        
        if not mes_deflacao:
            return None
        
        # Assign partition
        particao = self._assign_partition(mes_deflacao)
        if particao is None:
            # Outside temporal scope, skip
            return None
        
        # Compute target variable: log(1 + price)
        # Log transformation handles price skewness (paper Section 4.4)
        log_preco = np.log1p(valor_deflacionado)
        
        # Generate unique ID
        item_id = str(uuid.uuid4())
        
        # Parse date for temporal features
        # `dataResultado` e o campo real do Compras.gov.br, no formato
        # "2025-06-27 00:00:00.0000000" (espaco, fracao de 7 digitos).
        date_str = str(item.get('dataResultado')
                       or item.get('data_homologacao')
                       or '')
        date_obj = None
        if date_str:
            head = date_str.split('.')[0]
            for fmt in ('%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S',
                        '%Y-%m-%d', '%Y-%m'):
                try:
                    date_obj = datetime.strptime(head, fmt)
                    break
                except ValueError:
                    continue
        if date_obj is None:
            # Fallback: use mes_deflacao
            date_obj = datetime.strptime(mes_deflacao + '-01', '%Y-%m-%d')
        
        # Extract features
        features = {
            # Primary key
            'id': item_id,
            
            # Identifiers (for joins and tracking).
            # Nomes reais do payload: idCompraItem / numeroControlePNCPCompra.
            'codigo_item_compra': _s(item.get('idCompraItem')
                                     or item.get('codigoItem'), 50),
            'numero_contratacao': _s(item.get('numeroControlePNCPCompra')
                                     or item.get('idContratacaoPNCP')
                                     or item.get('numeroControlePNCP'), 50),
            
            # Temporal
            'data_inclusao_pncp': item.get('dataInclusaoPncp'),
            'data_homologacao': date_obj,
            'mes_homologacao': mes_deflacao,
            
            # Text fields
            'descricao_bruta': (item.get('descricao_bruta')
                                or item.get('descricaodetalhada')
                                or item.get('descricaoResumida')
                                or ''),
            'tokens_limpos': item.get('tokens_limpos') or [],
            'substantivo_canonico': item.get('substantivo_canonico'),
            'especificacao_tecnica': item.get('especificacao_tecnica') or {},
            
            # Unit and price.
            # `quantidade` e o nome real (havia `quantidadeContratada`, inexistente).
            'unidade_medida_original': _s(item.get('unidadeMedida'), 20),
            'unidade_normalizada': _s(item.get('unidade_normalizada'), 20),
            'fator_conversao': item.get('fator_conversao'),
            'quantidade_contratada': (item.get('quantidade')
                                      if item.get('quantidade') is not None
                                      else item.get('quantidadeResultado')),
            'valor_unitario_observado': item.get('valorUnitarioResultado'),
            'valor_unitario_normalizado': valor_deflacionado,
            
            # Target variable
            'log_preco_normalizado': log_preco,
            
            # Categorical features.
            # codigoClasse e codItemCatalogo chegam como INTEIRO na API --
            # fatiar direto (`[:10]`) levantava TypeError.
            'catmat_codigo_classe': _s(item.get('codigoClasse'), 10),
            'catmat_codigo_pdm': _s(item.get('codigoPdm'), 20),
            'catmat_codigo_item': _s(item.get('codItemCatalogo'), 30),
            # Nome do PDM (Padrao Descritivo de Material). E a "familia" do
            # item no CATMAT -- usado como chave de agrupamento pelos
            # baselines por familia e para leitura humana dos alertas.
            'catmat_nome_pdm': _s(item.get('nomePdm'), 120),
            
            # Agency/organization
            'orgao_cnpj': _s(item.get('orgaoEntidadeCnpj'), 18),
            'orgao_codigo_unidade': _s(item.get('unidadeOrgaoCodigoUnidade'), 20),
            
            # Competitiveness (placeholder - not in API)
            'num_participantes': None,
            
            # Partition
            'particao': particao,
            
            # Atributos estruturados do template CATMAT ("CHAVE: VALOR").
            # Lidos da descricao DETALHADA, que e a que segue o padrao.
            'atributos_catmat': self._atributos_catmat(item),
            'catmat_codigo_item_catalogo': _s(item.get('codItemCatalogo'), 30),

            # Contexto da compra, conhecido ANTES do resultado (nao vaza o
            # preco pago). Ficam de fora, de proposito, o preco estimado e o
            # fornecedor vencedor -- ver models/tabular_plus.py.
            'criterio_julgamento': _s(item.get('criterioJulgamentoNome'), 60),
            'tipo_beneficio': _s(item.get('tipoBeneficioNome'), 80),
            'item_categoria': _s(item.get('itemCategoriaNome'), 60),
            'numero_grupo': item.get('numeroGrupo'),
            'margem_preferencia': bool(item.get('margemPreferenciaNormal')
                                       or item.get('margemPreferenciaAdicional')),
            'uf': (self.uasg_uf or {}).get(
                _s(item.get('unidadeOrgaoCodigoUnidade'), 20).zfill(6), ''),

            # Flags
            'tem_resultado': item.get('temResultado', True),
            'processado_em': datetime.utcnow()
        }
        
        return features
    
    def _atributos_catmat(self, item: Dict) -> Dict[str, str]:
        """Especificacao tecnica do item: catalogo oficial, senao a da compra."""
        desc_catalogo = self.catalogo.get(_s(item.get('codItemCatalogo'), 30))
        atributos = parse_template(desc_catalogo) if desc_catalogo else {}
        if not atributos:
            atributos = parse_template(
                item.get('descricaodetalhada') or item.get('descricaoDetalhada')
                or item.get('descricao_bruta') or '',
                chaves=self.chaves_template)
        return atributos

    def build_batch(self, items: List[Dict]) -> List[Dict]:
        """
        Build features for batch of items.
        
        Args:
            items: List of preprocessed items
        
        Returns:
            List of feature dictionaries (excludes invalid items)
        """
        from tqdm import tqdm
        
        features_list = []
        
        for item in tqdm(items, desc="Building features"):
            features = self.build_features(item)
            if features:
                features_list.append(features)
        
        return features_list
    
    def get_partition_stats(self, features_list: List[Dict]) -> Dict:
        """
        Compute statistics by partition.
        
        Args:
            features_list: List of feature dictionaries
        
        Returns:
            Dictionary with partition breakdowns
        """
        partition_counts = Counter(f['particao'] for f in features_list)
        
        # Price statistics by partition
        partition_stats = defaultdict(lambda: {'prices': [], 'log_prices': []})
        
        for f in features_list:
            p = f['particao']
            partition_stats[p]['prices'].append(f['valor_unitario_normalizado'])
            partition_stats[p]['log_prices'].append(f['log_preco_normalizado'])
        
        stats = {
            'total_items': len(features_list),
            'partition_counts': dict(partition_counts),
            'partition_percentages': {
                p: 100 * count / len(features_list)
                for p, count in partition_counts.items()
            }
        }
        
        # Add price stats per partition
        for partition in ['train', 'val', 'test']:
            if partition in partition_stats:
                prices = partition_stats[partition]['prices']
                log_prices = partition_stats[partition]['log_prices']
                
                stats[f'{partition}_price_stats'] = {
                    'count': len(prices),
                    'mean': float(np.mean(prices)),
                    'median': float(np.median(prices)),
                    'std': float(np.std(prices)),
                    'min': float(np.min(prices)),
                    'max': float(np.max(prices))
                }
                
                stats[f'{partition}_log_price_stats'] = {
                    'mean': float(np.mean(log_prices)),
                    'median': float(np.median(log_prices)),
                    'std': float(np.std(log_prices))
                }
        
        # Categorical feature coverage
        substantivo_counts = Counter(f['substantivo_canonico'] for f in features_list if f['substantivo_canonico'])
        catmat_counts = Counter(f['catmat_codigo_classe'] for f in features_list if f['catmat_codigo_classe'])
        
        stats['unique_substantivos'] = len(substantivo_counts)
        stats['unique_catmat_classes'] = len(catmat_counts)
        stats['top_5_substantivos'] = dict(substantivo_counts.most_common(5))
        stats['top_5_catmat_classes'] = dict(catmat_counts.most_common(5))
        
        return stats


def load_and_build_features(input_path: str, output_path: str,
                            train_months: Tuple[str, str] = ('2025-05', '2026-01'),
                            val_months: Tuple[str, str] = ('2026-02', '2026-03'),
                            test_months: Tuple[str, str] = ('2026-04', '2026-04')) -> Tuple[int, Dict]:
    """
    Load preprocessed items, build features, and save.
    
    Args:
        input_path: Path to items_normalized.jsonl.gz (output of Task 4)
        output_path: Path to save features.jsonl.gz
        train_months: Training period (start, end)
        val_months: Validation period
        test_months: Test period
    
    Returns:
        Tuple of (num_items, stats_dict)
    """
    print(f"Loading preprocessed items from {input_path}...")
    
    items = []
    with gzip.open(input_path, 'rt', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    
    print(f"Loaded {len(items)} preprocessed items")
    
    # Initialize feature builder
    catalogo = load_catalogo_descricoes()
    chaves = coletar_chaves(catalogo.values(), min_freq=10)
    print(f"Template CATMAT: {len(catalogo):,} itens de catalogo, "
          f"{len(chaves)} chaves conhecidas")
    builder = FeatureBuilder(train_months, val_months, test_months,
                             uasg_uf=load_uasg_uf(), catalogo=catalogo,
                             chaves_template=chaves)
    
    print(f"Temporal partitioning:")
    print(f"  Train: {train_months[0]} to {train_months[1]}")
    print(f"  Val:   {val_months[0]} to {val_months[1]}")
    print(f"  Test:  {test_months[0]} to {test_months[1]}")
    print()
    
    # Build features
    print("Building features...")
    features_list = builder.build_batch(items)
    
    # Compute stats
    stats = builder.get_partition_stats(features_list)
    
    # Save features
    print(f"Saving {len(features_list)} feature records to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with gzip.open(output_path, 'wt', encoding='utf-8') as f:
        for features in features_list:
            f.write(json.dumps(features, ensure_ascii=False, default=str) + '\n')
    
    print(f"✓ Feature engineering complete: {len(features_list)} items saved")
    print(f"  Train: {stats['partition_counts'].get('train', 0):,} ({stats['partition_percentages'].get('train', 0):.1f}%)")
    print(f"  Val:   {stats['partition_counts'].get('val', 0):,} ({stats['partition_percentages'].get('val', 0):.1f}%)")
    print(f"  Test:  {stats['partition_counts'].get('test', 0):,} ({stats['partition_percentages'].get('test', 0):.1f}%)")
    
    return len(features_list), stats


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python build_features.py <input_normalized_jsonl.gz>")
        print("Example: python build_features.py data/interim/items_normalized.jsonl.gz")
        sys.exit(1)
    
    input_path = sys.argv[1]
    output_path = 'data/processed/features.jsonl.gz'
    
    num_items, stats = load_and_build_features(input_path, output_path)
    
    print(f"\n{'='*60}")
    print("FEATURE ENGINEERING SUMMARY")
    print(f"{'='*60}")
    print(f"Total items: {stats['total_items']:,}")
    print(f"\nPartition breakdown:")
    for partition in ['train', 'val', 'test']:
        count = stats['partition_counts'].get(partition, 0)
        pct = stats['partition_percentages'].get(partition, 0)
        print(f"  {partition:5s}: {count:>6,} ({pct:>5.1f}%)")
    
    print(f"\nCategorical features:")
    print(f"  Unique substantivos: {stats['unique_substantivos']}")
    print(f"  Unique CATMAT classes: {stats['unique_catmat_classes']}")
    
    print(f"\nTop 5 substantivos:")
    for noun, count in stats['top_5_substantivos'].items():
        print(f"  {noun:<15}: {count:>6,}")
    
    print(f"\nPrice distribution (train set):")
    if 'train_price_stats' in stats:
        train_stats = stats['train_price_stats']
        print(f"  Mean:   R$ {train_stats['mean']:.4f}")
        print(f"  Median: R$ {train_stats['median']:.4f}")
        print(f"  Std:    R$ {train_stats['std']:.4f}")
        print(f"  Range:  R$ {train_stats['min']:.4f} - R$ {train_stats['max']:.4f}")
    
    print(f"\n{'='*60}")
