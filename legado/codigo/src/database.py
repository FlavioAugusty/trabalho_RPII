"""
Database models and connection management for the overpricing detection system.

Uses SQLAlchemy ORM to define normalized tables for items, agencies, CATMAT catalog,
IPCA index, model predictions, and alerts.
"""

from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text, Boolean, ForeignKey, Index, ARRAY
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy.dialects.postgresql import UUID, JSONB
import uuid
import os

Base = declarative_base()


class IPCAIndex(Base):
    """IPCA chain index for deflation."""
    __tablename__ = 'ipca_index'
    
    id = Column(Integer, primary_key=True)
    mes_referencia = Column(String(7), nullable=False, unique=True, index=True)  # YYYY-MM
    variacao_mensal = Column(Float, nullable=False)  # Percentage variation
    indice_encadeado = Column(Float, nullable=False)  # Chain index (base=1.0 at start)
    data_atualizacao = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<IPCAIndex(mes={self.mes_referencia}, indice={self.indice_encadeado:.4f})>"


class Agency(Base):
    """Government agencies (UASG/órgãos)."""
    __tablename__ = 'agencies'
    
    id = Column(Integer, primary_key=True)
    codigo_uasg = Column(String(20), unique=True, index=True)
    codigo_orgao = Column(String(20), index=True)
    nome_orgao = Column(Text)
    cnpj = Column(String(18), index=True)
    regiao = Column(String(2))  # Derived from UF
    uf = Column(String(2))
    municipio = Column(String(100))
    data_atualizacao = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    items = relationship("Item", back_populates="agency")
    
    def __repr__(self):
        return f"<Agency(uasg={self.codigo_uasg}, orgao={self.codigo_orgao})>"


class CATMATItem(Base):
    """CATMAT catalog items (grupo/classe/PDM/item)."""
    __tablename__ = 'catmat'
    
    id = Column(Integer, primary_key=True)
    codigo_grupo = Column(String(10), index=True)
    nome_grupo = Column(Text)
    codigo_classe = Column(String(10), index=True)
    nome_classe = Column(Text)
    codigo_pdm = Column(String(20), unique=True, index=True)
    nome_pdm = Column(Text)
    codigo_item_catalogo = Column(String(30), index=True)
    descricao_item_catalogo = Column(Text)
    unidade_fornecimento_oficial = Column(String(20))
    data_atualizacao = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    items = relationship("Item", back_populates="catmat")
    
    def __repr__(self):
        return f"<CATMATItem(classe={self.codigo_classe}, pdm={self.codigo_pdm})>"


class Item(Base):
    """Procurement items with preprocessed features."""
    __tablename__ = 'items'
    
    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    
    # Raw identifiers
    codigo_item_compra = Column(String(50), index=True)  # From API
    numero_contratacao = Column(String(50), index=True)
    
    # Temporal
    data_inclusao_pncp = Column(DateTime, index=True)
    data_homologacao = Column(DateTime, index=True)
    mes_homologacao = Column(String(7), index=True)  # YYYY-MM for partitioning
    
    # Text fields
    descricao_bruta = Column(Text, nullable=False)
    tokens_limpos = Column(ARRAY(String))  # Sanitized tokens
    substantivo_canonico = Column(String(100), index=True)
    especificacao_tecnica = Column(JSONB)  # {formato, cor, material, acondicionamento, ...}
    
    # Unit and price
    unidade_medida_original = Column(String(20))
    unidade_normalizada = Column(String(20), index=True)
    fator_conversao = Column(Float)  # Multiplier to canonical unit
    quantidade_contratada = Column(Float)
    valor_unitario_observado = Column(Float)  # Original from API
    valor_unitario_normalizado = Column(Float, index=True)  # Deflated + unit-converted
    
    # Target variable
    log_preco_normalizado = Column(Float, index=True)  # log(1 + valor_unitario_normalizado)
    
    # Foreign keys
    catmat_id = Column(Integer, ForeignKey('catmat.id'), index=True)
    agency_id = Column(Integer, ForeignKey('agencies.id'), index=True)
    
    # Competitiveness (placeholder)
    num_participantes = Column(Integer)  # NULL initially (not in API)
    
    # Partition indicator
    particao = Column(String(10), index=True)  # 'train', 'val', 'test'
    
    # Metadata
    tem_resultado = Column(Boolean, default=True)
    processado_em = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    catmat = relationship("CATMATItem", back_populates="items")
    agency = relationship("Agency", back_populates="items")
    predictions = relationship("Prediction", back_populates="item")
    alerts = relationship("Alert", back_populates="item")
    
    # Indexes for common queries
    __table_args__ = (
        Index('idx_item_partition_date', 'particao', 'data_homologacao'),
        Index('idx_item_catmat_partition', 'catmat_id', 'particao'),
    )
    
    def __repr__(self):
        return f"<Item(id={str(self.id)[:8]}, substantivo={self.substantivo_canonico}, preco={self.valor_unitario_normalizado})>"


class Prediction(Base):
    """Model predictions for items."""
    __tablename__ = 'predictions'
    
    id = Column(Integer, primary_key=True)
    item_id = Column(UUID(as_uuid=True), ForeignKey('items.id'), nullable=False, index=True)
    model_id = Column(String(50), nullable=False, index=True)  # 'baseline_catmat', 'rf_tfidf', 'xgb_bert', etc.
    
    # Predictions in log scale
    log_preco_predito = Column(Float, nullable=False)
    
    # Residuals
    residuo_log = Column(Float)  # log_observed - log_predicted
    razao_preco = Column(Float, index=True)  # R_i = observed / predicted ≈ exp(residuo_log)
    
    # Metadata
    predicao_em = Column(DateTime, default=datetime.utcnow)
    versao_modelo = Column(String(20))
    
    # Relationship
    item = relationship("Item", back_populates="predictions")
    
    __table_args__ = (
        Index('idx_prediction_model_item', 'model_id', 'item_id'),
        Index('idx_prediction_ratio', 'model_id', 'razao_preco'),
    )
    
    def __repr__(self):
        return f"<Prediction(model={self.model_id}, item={str(self.item_id)[:8]}, R={self.razao_preco:.2f})>"


class Alert(Base):
    """Overpricing alerts with SHAP explanations."""
    __tablename__ = 'alerts'
    
    id = Column(Integer, primary_key=True)
    item_id = Column(UUID(as_uuid=True), ForeignKey('items.id'), nullable=False, index=True)
    prediction_id = Column(Integer, ForeignKey('predictions.id'), nullable=False)
    
    # Alert properties
    razao_preco = Column(Float, nullable=False, index=True)  # R_i
    severidade = Column(String(20), nullable=False, index=True)  # 'moderate', 'high', 'critical'
    limiar_usado = Column(Float)  # τ threshold
    
    # SHAP explainability
    shap_top_contribuicoes = Column(JSONB)  # {feature_name: {value, shap_value, direction}}
    explicacao_texto = Column(Text)  # Human-readable explanation
    
    # Metadata
    gerado_em = Column(DateTime, default=datetime.utcnow)
    modelo_id = Column(String(50), index=True)
    
    # Relationship
    item = relationship("Item", back_populates="alerts")
    
    __table_args__ = (
        Index('idx_alert_severity_ratio', 'severidade', 'razao_preco'),
    )
    
    def __repr__(self):
        return f"<Alert(item={str(self.item_id)[:8]}, R={self.razao_preco:.2f}, sev={self.severidade})>"


def get_engine(echo=False):
    """
    Create database engine from environment variable or default to local PostgreSQL.
    
    Expects DATABASE_URL in format: postgresql://user:password@host:port/dbname
    Defaults to: postgresql://postgres:postgres@localhost:5432/sobreprecodb
    """
    database_url = os.getenv('DATABASE_URL', 'postgresql://postgres:postgres@localhost:5432/sobreprecodb')
    return create_engine(database_url, echo=echo)


def get_session(engine=None):
    """Create a new database session."""
    if engine is None:
        engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()


def create_all_tables(engine=None, drop_existing=False):
    """
    Create all tables defined in the models.
    
    Args:
        engine: SQLAlchemy engine. If None, creates from get_engine()
        drop_existing: If True, drops all tables before creating (DANGEROUS)
    """
    if engine is None:
        engine = get_engine()
    
    if drop_existing:
        print("WARNING: Dropping all existing tables...")
        Base.metadata.drop_all(engine)
    
    Base.metadata.create_all(engine)
    print(f"Created tables: {', '.join(Base.metadata.tables.keys())}")
