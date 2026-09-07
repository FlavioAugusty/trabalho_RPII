"""
Unit tests for unit normalization and IPCA deflation modules.
"""

import pytest
import sys
from pathlib import Path
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.units import UnitNormalizer
from preprocessing.deflation import IPCADeflator


class TestUnitNormalizer:
    """Test unit normalization."""
    
    @pytest.fixture
    def normalizer(self):
        return UnitNormalizer()
    
    def test_embedded_quantity_caixa_resmas(self, normalizer):
        """Should extract embedded quantity from 'CX C/ 10 RESMAS'."""
        desc = "PAPEL A4 CX C/ 10 RESMAS"
        result = normalizer.extract_embedded_unit_info(desc)
        
        assert result is not None
        container, quantity, base_unit = result
        assert container in ['CAIXA', 'CX']
        assert quantity == 10
        assert base_unit == 'RESMA'
    
    def test_embedded_quantity_pacote_unidades(self, normalizer):
        """Should extract embedded quantity from 'PACOTE 12 UNIDADES'."""
        desc = "CANETA AZUL PACOTE 12 UNIDADES"
        result = normalizer.extract_embedded_unit_info(desc)
        
        assert result is not None
        _, quantity, base_unit = result
        assert quantity == 12
        assert base_unit == 'UNIDADE'
    
    def test_no_embedded_quantity(self, normalizer):
        """Should return None when no embedded quantity."""
        desc = "PAPEL A4 BRANCO"
        result = normalizer.extract_embedded_unit_info(desc)
        assert result is None
    
    def test_normalize_papel_with_resma(self, normalizer):
        """Should normalize papel sold by resma to FOLHA."""
        item = {
            'descricao_bruta': 'PAPEL A4 RESMA 500 FOLHAS',
            'substantivo_canonico': 'papel',
            'unidadeMedida': 'RESMA',
            'valorUnitarioResultado': 25.00
        }
        
        result = normalizer.normalize_unit(item)
        
        assert result['normalizacao_sucesso']
        assert result['unidade_normalizada'] == 'FOLHA'
        assert result['fator_conversao'] == 500  # 1 resma = 500 folhas
        assert result['valor_unitario_normalizado'] == 25.00 / 500
    
    def test_normalize_caixa_com_resmas(self, normalizer):
        """Should handle compound units: caixa with resmas."""
        item = {
            'descricao_bruta': 'PAPEL A4 CAIXA C/ 10 RESMAS',
            'substantivo_canonico': 'papel',
            'unidadeMedida': 'CX',
            'valorUnitarioResultado': 250.00
        }
        
        result = normalizer.normalize_unit(item)
        
        assert result['normalizacao_sucesso']
        assert result['unidade_normalizada'] == 'FOLHA'
        # 10 resmas × 500 folhas/resma = 5000 folhas
        assert result['fator_conversao'] == 5000
        assert result['valor_unitario_normalizado'] == 250.00 / 5000
    
    def test_normalize_caneta_unidade(self, normalizer):
        """Should normalize caneta (already in UNIDADE)."""
        item = {
            'descricao_bruta': 'CANETA AZUL',
            'substantivo_canonico': 'caneta',
            'unidadeMedida': 'UN',
            'valorUnitarioResultado': 1.50
        }
        
        result = normalizer.normalize_unit(item)
        
        assert result['normalizacao_sucesso']
        assert result['unidade_normalizada'] == 'UNIDADE'
        assert result['fator_conversao'] == 1.0
        assert result['valor_unitario_normalizado'] == 1.50
    
    def test_missing_price(self, normalizer):
        """Should not normalize if price is missing."""
        item = {
            'descricao_bruta': 'PAPEL A4',
            'substantivo_canonico': 'papel',
            'unidadeMedida': 'UN',
            'valorUnitarioResultado': None
        }
        
        result = normalizer.normalize_unit(item)
        assert not result['normalizacao_sucesso']
    
    def test_zero_price(self, normalizer):
        """Should not normalize if price is zero."""
        item = {
            'descricao_bruta': 'PAPEL A4',
            'substantivo_canonico': 'papel',
            'unidadeMedida': 'UN',
            'valorUnitarioResultado': 0.0
        }
        
        result = normalizer.normalize_unit(item)
        assert not result['normalizacao_sucesso']


class TestIPCADeflator:
    """Test IPCA deflation."""
    
    @pytest.fixture
    def deflator(self):
        """Create deflator with synthetic IPCA data."""
        deflator = IPCADeflator(base_month='2026-04')
        
        # Manually set synthetic IPCA index
        # Simulate: 2026-01 to 2026-04 with increasing inflation
        deflator.ipca_index = {
            '2026-01': 1.000,  # Base index at Jan
            '2026-02': 1.005,  # 0.5% inflation
            '2026-03': 1.010,  # 0.5% more
            '2026-04': 1.015,  # 0.5% more
        }
        deflator.base_index = deflator.ipca_index['2026-04']
        
        return deflator
    
    def test_deflate_at_base_month(self, deflator):
        """Deflating at base month should return same price."""
        price = 100.0
        month = '2026-04'
        
        deflated = deflator.deflate_price(price, month)
        
        assert deflated == pytest.approx(100.0, rel=1e-6)
    
    def test_deflate_past_month(self, deflator):
        """Deflating past month should increase real value (remove inflation)."""
        price = 100.0
        month = '2026-01'  # Earlier than base
        
        deflated = deflator.deflate_price(price, month)
        
        # Formula: 100 × (1.015 / 1.000) = 101.5
        assert deflated == pytest.approx(101.5, rel=1e-3)
    
    def test_deflate_nonexistent_month(self, deflator):
        """Should return None for month not in index."""
        price = 100.0
        month = '2025-12'
        
        deflated = deflator.deflate_price(price, month)
        assert deflated is None
    
    def test_deflate_item(self, deflator):
        """Should deflate item with date field."""
        item = {
            'dataResultadoCompra': '2026-02-15T10:30:00',
            'valor_unitario_normalizado': 100.0
        }
        
        result = deflator.deflate_item(item, 
                                      date_field='dataResultadoCompra',
                                      price_field='valor_unitario_normalizado')
        
        assert result['deflacao_sucesso']
        assert result['mes_deflacao'] == '2026-02'
        # 100 × (1.015 / 1.005) = 100.995
        assert result['valor_deflacionado'] == pytest.approx(100.995, rel=1e-3)
    
    def test_deflate_item_with_yyyy_mm(self, deflator):
        """Should handle date already in YYYY-MM format."""
        item = {
            'dataResultadoCompra': '2026-03',
            'valor_unitario_normalizado': 50.0
        }
        
        result = deflator.deflate_item(item,
                                      date_field='dataResultadoCompra',
                                      price_field='valor_unitario_normalizado')
        
        assert result['deflacao_sucesso']
        assert result['mes_deflacao'] == '2026-03'
    
    def test_deflate_item_missing_date(self, deflator):
        """Should not deflate if date is missing."""
        item = {
            'valor_unitario_normalizado': 100.0
        }
        
        result = deflator.deflate_item(item,
                                      date_field='dataResultadoCompra',
                                      price_field='valor_unitario_normalizado')
        
        assert not result['deflacao_sucesso']
    
    def test_deflate_item_invalid_price(self, deflator):
        """Should not deflate if price is invalid."""
        item = {
            'dataResultadoCompra': '2026-02',
            'valor_unitario_normalizado': -10.0
        }
        
        result = deflator.deflate_item(item,
                                      date_field='dataResultadoCompra',
                                      price_field='valor_unitario_normalizado')
        
        assert not result['deflacao_sucesso']


class TestIntegration:
    """Integration tests for full normalization pipeline."""
    
    def test_full_pipeline(self):
        """Test complete normalization: units + deflation."""
        # Step 1: Unit normalization
        normalizer = UnitNormalizer()
        
        item = {
            'descricao_bruta': 'PAPEL A4 RESMA 500 FOLHAS',
            'substantivo_canonico': 'papel',
            'unidadeMedida': 'RESMA',
            'valorUnitarioResultado': 30.00,
            'dataResultadoCompra': '2026-02'
        }
        
        item = normalizer.normalize_unit(item)
        
        assert item['normalizacao_sucesso']
        assert item['valor_unitario_normalizado'] == 30.00 / 500  # 0.06 per sheet
        
        # Step 2: Deflation
        deflator = IPCADeflator(base_month='2026-04')
        deflator.ipca_index = {
            '2026-02': 1.005,
            '2026-04': 1.015
        }
        deflator.base_index = 1.015
        
        item = deflator.deflate_item(item,
                                    date_field='dataResultadoCompra',
                                    price_field='valor_unitario_normalizado')
        
        assert item['deflacao_sucesso']
        # 0.06 × (1.015 / 1.005) ≈ 0.06059
        expected = (30.00 / 500) * (1.015 / 1.005)
        assert item['valor_deflacionado'] == pytest.approx(expected, rel=1e-4)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
