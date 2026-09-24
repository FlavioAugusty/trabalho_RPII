"""
Load features into PostgreSQL database.

Performs bulk insert of feature records into the database schema defined in src/database.py.
Handles CATMAT catalog and agency data joins.
"""

import json
import gzip
import sys
from pathlib import Path
from typing import List, Dict
from datetime import datetime
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy import func

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from database import (
    get_engine, get_session, Base,
    Item, CATMATItem, Agency, IPCAIndex
)


class DatabaseLoader:
    """
    Loads feature data into PostgreSQL database.
    """
    
    def __init__(self, engine=None):
        """
        Initialize loader with database engine.
        
        Args:
            engine: SQLAlchemy engine (creates new if None)
        """
        if engine is None:
            from database import get_engine
            engine = get_engine()
        
        self.engine = engine
        self.session = get_session(engine)
    
    def load_ipca(self, ipca_path: str):
        """
        Load IPCA index data.
        
        Args:
            ipca_path: Path to IPCA JSONL file
        """
        print(f"Loading IPCA data from {ipca_path}...")
        
        # Handle both .jsonl and .jsonl.gz
        if ipca_path.endswith('.gz'):
            open_func = lambda p: gzip.open(p, 'rt', encoding='utf-8')
        else:
            open_func = lambda p: open(p, 'r', encoding='utf-8')
        
        # Build chain index
        ipca_records = []
        variations = []
        
        with open_func(ipca_path) as f:
            for line in f:
                entry = json.loads(line)
                date_str = entry.get('data', '')  # DD/MM/YYYY
                value_str = entry.get('valor', '0')
                
                if date_str and value_str:
                    date_obj = datetime.strptime(date_str, '%d/%m/%Y')
                    month_key = date_obj.strftime('%Y-%m')
                    variation = float(value_str.replace(',', '.'))
                    variations.append((month_key, variation))
        
        # Sort and build chain
        variations.sort(key=lambda x: x[0])
        chain_index = 1.0
        
        for month_key, variation_pct in variations:
            chain_index *= (1 + variation_pct / 100)
            
            ipca_records.append({
                'mes_referencia': month_key,
                'variacao_mensal': variation_pct,
                'indice_encadeado': chain_index,
                'data_atualizacao': datetime.utcnow()
            })
        
        # Bulk insert with conflict handling (upsert)
        if ipca_records:
            stmt = insert(IPCAIndex).values(ipca_records)
            stmt = stmt.on_conflict_do_update(
                index_elements=['mes_referencia'],
                set_={
                    'variacao_mensal': stmt.excluded.variacao_mensal,
                    'indice_encadeado': stmt.excluded.indice_encadeado,
                    'data_atualizacao': datetime.utcnow()
                }
            )
            self.session.execute(stmt)
            self.session.commit()
        
        print(f"✓ Loaded {len(ipca_records)} IPCA records")
    
    def load_catmat(self, catalog_path: str):
        """
        Load CATMAT catalog data.
        
        Args:
            catalog_path: Path to CATMAT catalog directory
        """
        print(f"Loading CATMAT catalog from {catalog_path}...")
        
        catalog_dir = Path(catalog_path)
        if not catalog_dir.exists():
            print(f"⚠️  Catalog directory not found: {catalog_path}")
            return
        
        catmat_records = []
        
        # Load PDM (Padrão Descritivo de Material)
        pdm_file = catalog_dir / 'materiais_pdm.jsonl.gz'
        if pdm_file.exists():
            with gzip.open(pdm_file, 'rt', encoding='utf-8') as f:
                for line in f:
                    pdm = json.loads(line)
                    catmat_records.append({
                        'codigo_grupo': pdm.get('codigoGrupo', '')[:10],
                        'nome_grupo': pdm.get('nomeGrupo', ''),
                        'codigo_classe': pdm.get('codigoClasse', '')[:10],
                        'nome_classe': pdm.get('nomeClasse', ''),
                        'codigo_pdm': pdm.get('codigoPdm', '')[:20],
                        'nome_pdm': pdm.get('nomePdm', ''),
                        'codigo_item_catalogo': None,
                        'descricao_item_catalogo': None,
                        'unidade_fornecimento_oficial': None,
                        'data_atualizacao': datetime.utcnow()
                    })
        
        # Bulk insert with conflict handling
        if catmat_records:
            # Use upsert to handle duplicates
            stmt = insert(CATMATItem).values(catmat_records)
            stmt = stmt.on_conflict_do_update(
                index_elements=['codigo_pdm'],
                set_={'data_atualizacao': datetime.utcnow()}
            )
            self.session.execute(stmt)
            self.session.commit()
        
        print(f"✓ Loaded {len(catmat_records)} CATMAT records")
    
    def load_agencies(self, catalog_path: str):
        """
        Load agency (UASG) data.
        
        Args:
            catalog_path: Path to catalog directory
        """
        print(f"Loading agencies from {catalog_path}...")
        
        catalog_dir = Path(catalog_path)
        if not catalog_dir.exists():
            print(f"⚠️  Catalog directory not found: {catalog_path}")
            return
        
        agency_records = []
        
        # Load UASG
        uasg_file = catalog_dir / 'uasg.jsonl.gz'
        if uasg_file.exists():
            with gzip.open(uasg_file, 'rt', encoding='utf-8') as f:
                for line in f:
                    uasg = json.loads(line)
                    
                    # Extract region from UF
                    uf = uasg.get('uf', '')
                    regiao_map = {
                        'AC': 'N', 'AM': 'N', 'AP': 'N', 'PA': 'N', 'RO': 'N', 'RR': 'N', 'TO': 'N',
                        'AL': 'NE', 'BA': 'NE', 'CE': 'NE', 'MA': 'NE', 'PB': 'NE', 'PE': 'NE', 'PI': 'NE', 'RN': 'NE', 'SE': 'NE',
                        'DF': 'CO', 'GO': 'CO', 'MT': 'CO', 'MS': 'CO',
                        'ES': 'SE', 'MG': 'SE', 'RJ': 'SE', 'SP': 'SE',
                        'PR': 'S', 'RS': 'S', 'SC': 'S'
                    }
                    regiao = regiao_map.get(uf, None)
                    
                    agency_records.append({
                        'codigo_uasg': uasg.get('codigoUasg', '')[:20],
                        'codigo_orgao': uasg.get('codigoOrgao', '')[:20],
                        'nome_orgao': uasg.get('nomeOrgao', ''),
                        'cnpj': uasg.get('cnpj', '')[:18],
                        'regiao': regiao,
                        'uf': uf[:2],
                        'municipio': uasg.get('municipio', '')[:100],
                        'data_atualizacao': datetime.utcnow()
                    })
        
        # Bulk insert
        if agency_records:
            stmt = insert(Agency).values(agency_records)
            stmt = stmt.on_conflict_do_update(
                index_elements=['codigo_uasg'],
                set_={'data_atualizacao': datetime.utcnow()}
            )
            self.session.execute(stmt)
            self.session.commit()
        
        print(f"✓ Loaded {len(agency_records)} agency records")
    
    def load_items(self, features_path: str, batch_size: int = 1000):
        """
        Load item features into database.
        
        Args:
            features_path: Path to features.jsonl.gz
            batch_size: Number of records per bulk insert
        """
        print(f"Loading items from {features_path}...")
        
        # Read features
        items_batch = []
        total_loaded = 0
        
        with gzip.open(features_path, 'rt', encoding='utf-8') as f:
            for line in f:
                feature = json.loads(line)
                
                # Map feature dict to Item model fields
                item_record = {
                    'id': feature['id'],
                    'codigo_item_compra': feature.get('codigo_item_compra'),
                    'numero_contratacao': feature.get('numero_contratacao'),
                    'data_inclusao_pncp': feature.get('data_inclusao_pncp'),
                    'data_homologacao': feature.get('data_homologacao'),
                    'mes_homologacao': feature.get('mes_homologacao'),
                    'descricao_bruta': feature.get('descricao_bruta'),
                    'tokens_limpos': feature.get('tokens_limpos'),
                    'substantivo_canonico': feature.get('substantivo_canonico'),
                    'especificacao_tecnica': feature.get('especificacao_tecnica'),
                    'unidade_medida_original': feature.get('unidade_medida_original'),
                    'unidade_normalizada': feature.get('unidade_normalizada'),
                    'fator_conversao': feature.get('fator_conversao'),
                    'quantidade_contratada': feature.get('quantidade_contratada'),
                    'valor_unitario_observado': feature.get('valor_unitario_observado'),
                    'valor_unitario_normalizado': feature.get('valor_unitario_normalizado'),
                    'log_preco_normalizado': feature.get('log_preco_normalizado'),
                    'num_participantes': feature.get('num_participantes'),
                    'particao': feature.get('particao'),
                    'tem_resultado': feature.get('tem_resultado', True),
                    'processado_em': feature.get('processado_em', datetime.utcnow())
                }
                
                # Note: catmat_id and agency_id will be NULL initially
                # They can be joined in a post-processing step if needed
                
                items_batch.append(item_record)
                
                if len(items_batch) >= batch_size:
                    # Bulk insert
                    self.session.bulk_insert_mappings(Item, items_batch)
                    self.session.commit()
                    total_loaded += len(items_batch)
                    print(f"  Loaded {total_loaded:,} items...", end='\r')
                    items_batch = []
        
        # Insert remaining
        if items_batch:
            self.session.bulk_insert_mappings(Item, items_batch)
            self.session.commit()
            total_loaded += len(items_batch)
        
        print(f"\n✓ Loaded {total_loaded:,} item records")
        
        return total_loaded
    
    def get_load_stats(self) -> Dict:
        """
        Get database load statistics.
        
        Returns:
            Dictionary with row counts per table
        """
        stats = {}
        
        stats['ipca_records'] = self.session.query(func.count(IPCAIndex.id)).scalar()
        stats['catmat_records'] = self.session.query(func.count(CATMATItem.id)).scalar()
        stats['agency_records'] = self.session.query(func.count(Agency.id)).scalar()
        stats['item_records'] = self.session.query(func.count(Item.id)).scalar()
        
        # Partition breakdown
        for partition in ['train', 'val', 'test']:
            count = self.session.query(func.count(Item.id)).filter(Item.particao == partition).scalar()
            stats[f'{partition}_items'] = count
        
        return stats
    
    def close(self):
        """Close database session."""
        self.session.close()


def main():
    """Main entry point for database loading."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Load features into PostgreSQL database')
    parser.add_argument('--features', required=True,
                       help='Path to features.jsonl.gz')
    parser.add_argument('--ipca', default='data/raw/ipca/serie_completa.csv',
                       help='Path to IPCA data (CSV nativo do BCB/SGS 433)')
    parser.add_argument('--catalog', default='data/raw/compras_catalogo',
                       help='Path to CATMAT catalog directory')
    parser.add_argument('--skip-catalog', action='store_true',
                       help='Skip loading CATMAT and agencies (items only)')
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.features).exists():
        print(f"❌ Features file not found: {args.features}")
        sys.exit(1)
    
    print(f"{'='*60}")
    print("DATABASE LOADER")
    print(f"{'='*60}")
    print(f"Features: {args.features}")
    print(f"IPCA:     {args.ipca}")
    print(f"Catalog:  {args.catalog}")
    print()
    
    # Initialize loader
    loader = DatabaseLoader()
    
    try:
        # Load reference data
        if not args.skip_catalog:
            if Path(args.ipca).exists():
                loader.load_ipca(args.ipca)
            
            if Path(args.catalog).exists():
                loader.load_catmat(args.catalog)
                loader.load_agencies(args.catalog)
        
        # Load items
        loader.load_items(args.features)
        
        # Get final stats
        print(f"\n{'='*60}")
        print("DATABASE STATISTICS")
        print(f"{'='*60}")
        
        stats = loader.get_load_stats()
        for key, value in stats.items():
            print(f"  {key:<20}: {value:,}")
        
        print(f"\n✓ Database load complete")
        print(f"{'='*60}")
    
    finally:
        loader.close()


if __name__ == '__main__':
    main()
