"""
Unit tests for entity extraction module.

Tests:
- Canonical noun extraction
- Technical specification extraction (formato, cor, material, dimensões, etc.)
- Edge cases (missing attributes, ambiguous descriptions)
"""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.entities import EntityExtractor


@pytest.fixture
def extractor():
    """Create entity extractor instance."""
    return EntityExtractor(spacy_model='pt_core_news_sm')


class TestCanonicalNoun:
    """Test canonical noun extraction."""
    
    def test_simple_noun(self, extractor):
        """Should extract first meaningful noun."""
        result = extractor.extract("PAPEL SULFITE BRANCO A4")
        assert result['substantivo_canonico'] == 'papel'
    
    def test_compound_noun(self, extractor):
        """Should extract first noun from compound description."""
        result = extractor.extract("CANETA ESFEROGRÁFICA AZUL")
        assert result['substantivo_canonico'] in ['caneta', 'caneto']  # Lemmatization may vary
    
    def test_with_brand(self, extractor):
        """Should extract noun, not brand name."""
        result = extractor.extract("PAPEL SULFITE CHAMEX A4")
        assert result['substantivo_canonico'] == 'papel'
    
    def test_envelope(self, extractor):
        """Test envelope descriptions."""
        result = extractor.extract("ENVELOPE PARDO TAMANHO OFÍCIO")
        assert result['substantivo_canonico'] == 'envelope'
    
    def test_empty_text(self, extractor):
        """Should handle empty text gracefully."""
        result = extractor.extract("")
        assert result['substantivo_canonico'] is None


class TestFormatoExtraction:
    """Test formato (size/format) extraction."""
    
    def test_a4_format(self, extractor):
        """Should extract A4 format."""
        result = extractor.extract("PAPEL A4 BRANCO")
        assert result['especificacao_tecnica'].get('formato') == 'A4'
    
    def test_oficio_format(self, extractor):
        """Should extract ofício format."""
        result = extractor.extract("ENVELOPE OFÍCIO PARDO")
        assert result['especificacao_tecnica'].get('formato') == 'OFICIO'
    
    def test_no_format(self, extractor):
        """Should not extract formato if not present."""
        result = extractor.extract("CANETA AZUL")
        assert 'formato' not in result['especificacao_tecnica']


class TestCorExtraction:
    """Test color extraction."""
    
    def test_branco(self, extractor):
        """Should extract white color."""
        result = extractor.extract("PAPEL BRANCO A4")
        assert result['especificacao_tecnica'].get('cor') == 'branco'
    
    def test_azul(self, extractor):
        """Should extract blue color."""
        result = extractor.extract("CANETA AZUL ESFEROGRÁFICA")
        assert result['especificacao_tecnica'].get('cor') == 'azul'
    
    def test_multiple_colors(self, extractor):
        """Should extract first color if multiple mentioned."""
        result = extractor.extract("CANETA AZUL COM TAMPA VERMELHA")
        # Should prioritize first color
        assert result['especificacao_tecnica'].get('cor') in ['azul', 'vermelho']
    
    def test_pardo(self, extractor):
        """Should extract pardo (brown) color."""
        result = extractor.extract("ENVELOPE PARDO TAMANHO OFÍCIO")
        assert result['especificacao_tecnica'].get('cor') == 'pardo'


class TestMaterialExtraction:
    """Test material extraction."""
    
    def test_sulfite(self, extractor):
        """Should extract sulfite material."""
        result = extractor.extract("PAPEL SULFITE BRANCO")
        assert result['especificacao_tecnica'].get('material') == 'sulfite'
    
    def test_carbono(self, extractor):
        """Should extract carbon material."""
        result = extractor.extract("PAPEL CARBONO PRETO")
        assert result['especificacao_tecnica'].get('material') == 'carbono'
    
    def test_plastico(self, extractor):
        """Should extract plastic material."""
        result = extractor.extract("RÉGUA PLÁSTICA 30CM")
        assert result['especificacao_tecnica'].get('material') == 'plastico'
    
    def test_kraft(self, extractor):
        """Should extract kraft material."""
        result = extractor.extract("ENVELOPE KRAFT PARDO")
        assert result['especificacao_tecnica'].get('material') == 'kraft'


class TestDimensoesExtraction:
    """Test dimensions extraction."""
    
    def test_two_dimensions(self, extractor):
        """Should extract 2D dimensions."""
        result = extractor.extract("ENVELOPE 110X220MM")
        specs = result['especificacao_tecnica']
        assert 'dimensoes' in specs
        assert '110' in specs['dimensoes'] and '220' in specs['dimensoes']
    
    def test_three_dimensions(self, extractor):
        """Should extract 3D dimensions."""
        result = extractor.extract("CAIXA 30X20X15CM")
        specs = result['especificacao_tecnica']
        assert 'dimensoes' in specs
        # Should contain all three dimensions
        dim_str = specs['dimensoes']
        assert '30' in dim_str and '20' in dim_str and '15' in dim_str
    
    def test_dimensions_with_spaces(self, extractor):
        """Should handle dimensions with spaces."""
        result = extractor.extract("PAPEL 210 X 297 MM")
        assert 'dimensoes' in result['especificacao_tecnica']


class TestGramaturaExtraction:
    """Test gramatura (paper weight) extraction."""
    
    def test_75g(self, extractor):
        """Should extract 75g gramatura."""
        result = extractor.extract("PAPEL A4 75G BRANCO")
        assert result['especificacao_tecnica'].get('gramatura') == '75g'
    
    def test_gramatura_m2(self, extractor):
        """Should extract gramatura with g/m²."""
        result = extractor.extract("PAPEL 80G/M² A4")
        specs = result['especificacao_tecnica']
        assert 'gramatura' in specs
        assert '80g' in specs['gramatura']


class TestAcondicionamentoExtraction:
    """Test packaging/packaging extraction."""
    
    def test_caixa_com_quantidade(self, extractor):
        """Should extract box with quantity."""
        result = extractor.extract("PAPEL A4 CAIXA C/ 10 RESMAS")
        specs = result['especificacao_tecnica']
        assert 'acondicionamento' in specs
        assert 'caixa' in specs['acondicionamento'].lower()
        assert '10' in specs['acondicionamento']
    
    def test_resma(self, extractor):
        """Should extract resma (ream)."""
        result = extractor.extract("PAPEL RESMA 500 FOLHAS")
        specs = result['especificacao_tecnica']
        assert 'acondicionamento' in specs
        assert 'resma' in specs['acondicionamento'].lower()
    
    def test_pacote(self, extractor):
        """Should extract pacote (package)."""
        result = extractor.extract("CANETA PACOTE 12 UNIDADES")
        specs = result['especificacao_tecnica']
        assert 'acondicionamento' in specs
        assert 'pacote' in specs['acondicionamento'].lower()


class TestCapacidadeExtraction:
    """Test capacity/volume extraction."""
    
    def test_ml(self, extractor):
        """Should extract milliliters."""
        result = extractor.extract("ÁLCOOL GEL 500ML")
        specs = result['especificacao_tecnica']
        assert 'capacidade' in specs
        assert '500' in specs['capacidade']
        assert 'ml' in specs['capacidade'].lower()
    
    def test_litros(self, extractor):
        """Should extract liters."""
        result = extractor.extract("ÁGUA SANITÁRIA 2 LITROS")
        specs = result['especificacao_tecnica']
        assert 'capacidade' in specs
        assert '2' in specs['capacidade']


class TestNumeroExtraction:
    """Test number/model extraction."""
    
    def test_numero_simples(self, extractor):
        """Should extract simple number."""
        result = extractor.extract("CLIPS Nº 2/0")
        specs = result['especificacao_tecnica']
        assert 'numero' in specs
        assert '2/0' in specs['numero']
    
    def test_numero_com_grau(self, extractor):
        """Should extract number with degree symbol."""
        result = extractor.extract("GRAMPO Nº 26/6")
        specs = result['especificacao_tecnica']
        assert 'numero' in specs


class TestTipoExtraction:
    """Test tipo (subtype/category) extraction."""
    
    def test_papel_sulfite(self, extractor):
        """Should extract 'sulfite' as tipo for papel."""
        result = extractor.extract("PAPEL SULFITE BRANCO")
        specs = result['especificacao_tecnica']
        # Either captured as tipo or material
        assert 'sulfite' in str(specs.values()).lower()
    
    def test_caneta_esferografica(self, extractor):
        """Should extract 'esferografica' as tipo for caneta."""
        result = extractor.extract("CANETA ESFEROGRÁFICA AZUL")
        specs = result['especificacao_tecnica']
        # Should be captured somewhere
        noun = result['substantivo_canonico']
        assert noun == 'caneta' or 'esferograf' in str(specs.values()).lower()


class TestIntegration:
    """Integration tests with full descriptions."""
    
    def test_complete_description_1(self, extractor):
        """Test complex description with multiple attributes."""
        desc = "PAPEL SULFITE BRANCO A4 75G/M² RESMA C/ 500 FOLHAS"
        result = extractor.extract(desc)
        
        assert result['substantivo_canonico'] == 'papel'
        specs = result['especificacao_tecnica']
        
        # Should have multiple specs
        assert len(specs) >= 3
        assert specs.get('formato') == 'A4'
        assert 'branco' == specs.get('cor')
        assert '75g' in specs.get('gramatura', '')
    
    def test_complete_description_2(self, extractor):
        """Test envelope description."""
        desc = "ENVELOPE PARDO TAMANHO OFÍCIO (229X324MM)"
        result = extractor.extract(desc)
        
        assert result['substantivo_canonico'] == 'envelope'
        specs = result['especificacao_tecnica']
        
        assert 'pardo' == specs.get('cor')
        assert 'OFICIO' == specs.get('formato')
        assert 'dimensoes' in specs
    
    def test_complete_description_3(self, extractor):
        """Test caneta description."""
        desc = "CANETA ESFEROGRÁFICA AZUL CX. C/ 50 UN."
        result = extractor.extract(desc)
        
        noun = result['substantivo_canonico']
        assert noun in ['caneta', 'caneto']  # Lemmatization
        specs = result['especificacao_tecnica']
        
        assert 'azul' == specs.get('cor')
        assert 'acondicionamento' in specs


class TestBatchProcessing:
    """Test batch extraction."""
    
    def test_batch_extract(self, extractor):
        """Should process multiple items."""
        items = [
            {'descricao_bruta': 'PAPEL A4 BRANCO'},
            {'descricao_bruta': 'CANETA AZUL'},
            {'descricao_bruta': 'ENVELOPE PARDO'}
        ]
        
        results = extractor.extract_batch(items, text_field='descricao_bruta')
        
        assert len(results) == 3
        assert all('substantivo_canonico' in item for item in results)
        assert all('especificacao_tecnica' in item for item in results)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
