"""
SHAP explainability for overpricing alerts.

Generates SHAP (SHapley Additive exPlanations) decompositions for alerted items,
providing auditability per Lei 14.133/2021 requirements.

For each alert, computes feature contributions showing:
- Which features pushed the prediction up/down
- Magnitude of each feature's impact
- Direction (positive = increases price, negative = decreases)

Uses TreeSHAP (optimized for RF/XGBoost tree-based models) for efficiency.
Only computes SHAP for alerted items (not entire dataset).

Output: Top-5 positive and negative contributors per alert as JSONB in database.
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy import sparse
import pandas as pd
import shap
from tqdm import tqdm


class SHAPExplainer:
    """
    SHAP explainability for tree-based price prediction models.
    """
    
    def __init__(self, model, model_type: str = 'tree', random_state: int = 42):
        """
        Initialize SHAP explainer.
        
        Args:
            model: Trained model (RF or XGBoost)
            model_type: Type of explainer ('tree' for RF/XGBoost)
            random_state: semente da amostragem do background, para que a
                mesma explicacao seja reproduzivel entre execucoes
        """
        self.model = model
        self.model_type = model_type
        self.random_state = random_state
        self.explainer: Optional[shap.TreeExplainer] = None
    
    def _prepare_explainer(self, X_background: np.ndarray, max_background: int = 100):
        """
        Initialize SHAP TreeExplainer with background dataset.
        
        Args:
            X_background: Background dataset (typically training set sample)
            max_background: Max samples for background (for speed)
        """
        print(f"Initializing SHAP TreeExplainer...")
        
        # Sample background if too large.
        # Gerador com semente fixa: sem isso, duas execucoes sobre o mesmo
        # alerta produziam explicacoes diferentes, o que e inaceitavel para um
        # alerta que precisa sustentar justificativa de ato administrativo.
        if len(X_background) > max_background:
            rng = np.random.default_rng(self.random_state)
            indices = rng.choice(len(X_background), max_background, replace=False)
            X_background = X_background[indices]
        
        print(f"  Background samples: {len(X_background)}")
        
        # Initialize TreeExplainer
        if self.model_type == 'tree':
            self.explainer = shap.TreeExplainer(self.model)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        print(f"✓ SHAP explainer initialized")
    
    def explain_instances(self, X: np.ndarray, feature_names: List[str]) -> np.ndarray:
        """
        Compute SHAP values for instances.
        
        Args:
            X: Feature matrix for instances to explain
            feature_names: Names of features
        
        Returns:
            SHAP values array (n_samples, n_features)
        """
        if self.explainer is None:
            raise ValueError("Explainer not initialized. Call _prepare_explainer() first.")
        
        print(f"Computing SHAP values for {len(X)} instances...")
        
        # Compute SHAP values
        shap_values = self.explainer.shap_values(X)
        
        print(f"✓ SHAP values computed: {shap_values.shape}")
        
        return shap_values
    
    def explain_alert(self, X_instance: np.ndarray, feature_names: List[str],
                     feature_values: np.ndarray, top_k: int = 5,
                     agrupar_prefixo: Optional[Dict[str, str]] = None,
                     descrever=None) -> Dict:
        """
        Explain a single alert with top contributing features.
        
        Args:
            X_instance: Feature vector for single instance (1D array)
            feature_names: List of feature names
            feature_values: Original feature values (before encoding, for display)
            top_k: Number of top contributors to return
        
        Returns:
            Dictionary with top positive and negative contributors
        """
        if self.explainer is None:
            raise ValueError("Explainer not initialized")
        
        # Compute SHAP values for this instance
        shap_values = self.explainer.shap_values(X_instance.reshape(1, -1))[0]
        
        # Get base value (expected prediction on background)
        base_value = self.explainer.expected_value
        
        # Build dataframe for sorting
        contributions = []
        grupos: Dict[str, float] = {}
        for i, (name, shap_val, feature_val) in enumerate(zip(feature_names, shap_values, feature_values)):
            # Agrupamento opcional (ex.: todos os n-gramas numa so barra). A
            # soma de valores SHAP de um grupo e a contribuicao exata do grupo.
            if agrupar_prefixo:
                destino = next((g for p, g in agrupar_prefixo.items()
                                if name.startswith(p)), None)
                if destino is not None:
                    grupos[destino] = grupos.get(destino, 0.0) + float(shap_val)
                    continue
            registro = {
                'feature': name,
                'shap_value': float(shap_val),
                'feature_value': float(feature_val),
                'abs_shap': abs(float(shap_val))
            }
            if descrever is not None:
                try:
                    registro['valor_legivel'] = descrever(name, float(feature_val))
                except Exception:
                    registro['valor_legivel'] = ''
            contributions.append(registro)
        for nome, total in grupos.items():
            contributions.append({'feature': nome, 'shap_value': total,
                                  'feature_value': float('nan'),
                                  'abs_shap': abs(total),
                                  'valor_legivel': ''})
        
        df = pd.DataFrame(contributions)
        
        # Sort by absolute SHAP value
        df_sorted = df.sort_values('abs_shap', ascending=False)
        
        # Top positive contributors (increase predicted price)
        df_positive = df_sorted[df_sorted['shap_value'] > 0].head(top_k)
        cols = [c for c in ('feature', 'shap_value', 'feature_value', 'valor_legivel')
                if c in df_sorted.columns]
        top_positive = df_positive[cols].to_dict('records')
        
        # Top negative contributors (decrease predicted price)
        df_negative = df_sorted[df_sorted['shap_value'] < 0].head(top_k)
        top_negative = df_negative[cols].to_dict('records')
        
        explanation = {
            'base_value': float(base_value),
            'prediction_delta': float(sum(shap_values)),  # Sum of SHAP values
            'top_positive_contributors': top_positive,
            'top_negative_contributors': top_negative
        }
        
        return explanation
    
    def generate_human_explanation(self, explanation: Dict, item: Dict,
                                   feature_names: List[str]) -> str:
        """
        Generate human-readable explanation text from SHAP decomposition.
        
        Args:
            explanation: SHAP explanation dictionary from explain_alert()
            item: Item metadata (for context)
            feature_names: Feature names
        
        Returns:
            Human-readable explanation string
        """
        lines = []
        
        # Header
        substantivo = item.get('substantivo_canonico', 'item')
        catmat = item.get('catmat_codigo_classe', 'N/A')
        lines.append(f"ALERTA: Possível sobrepreço detectado para '{substantivo}' (CATMAT {catmat})")
        lines.append("")
        
        # Price information
        valor_obs = item.get('valor_observado', 0)
        valor_pred = item.get('valor_predito', 0)
        razao = item.get('razao_preco', 1)
        lines.append(f"Preço observado: R$ {valor_obs:.2f}")
        lines.append(f"Preço estimado: R$ {valor_pred:.2f}")
        lines.append(f"Razão (R_i): {razao:.2f}x")
        lines.append("")
        
        # Top contributors pushing price UP
        if explanation['top_positive_contributors']:
            lines.append("Fatores que AUMENTARAM a previsão:")
            for contrib in explanation['top_positive_contributors']:
                feat = contrib['feature']
                shap_val = contrib['shap_value']
                feat_val = contrib['feature_value']
                
                # Interpret feature
                if feat.startswith('log_quantidade'):
                    lines.append(f"  • Quantidade contratada (log={feat_val:.2f}): +{shap_val:.4f}")
                elif feat.startswith('catmat'):
                    lines.append(f"  • Categoria CATMAT: +{shap_val:.4f}")
                elif feat.startswith('orgao'):
                    lines.append(f"  • Órgão contratante: +{shap_val:.4f}")
                elif feat.startswith('mes'):
                    lines.append(f"  • Período da compra: +{shap_val:.4f}")
                elif contrib.get('valor_legivel') not in (None, ''):
                    lines.append(f"  • {feat} = {contrib['valor_legivel']}: +{shap_val:.4f}")
                else:
                    lines.append(f"  • Característica textual ({feat[:30]}...): +{shap_val:.4f}")
            lines.append("")
        
        # Top contributors pushing price DOWN
        if explanation['top_negative_contributors']:
            lines.append("Fatores que DIMINUÍRAM a previsão:")
            for contrib in explanation['top_negative_contributors']:
                feat = contrib['feature']
                shap_val = contrib['shap_value']
                feat_val = contrib['feature_value']
                
                if feat.startswith('log_quantidade'):
                    lines.append(f"  • Quantidade contratada (log={feat_val:.2f}): {shap_val:.4f}")
                elif feat.startswith('catmat'):
                    lines.append(f"  • Categoria CATMAT: {shap_val:.4f}")
                elif feat.startswith('orgao'):
                    lines.append(f"  • Órgão contratante: {shap_val:.4f}")
                elif feat.startswith('mes'):
                    lines.append(f"  • Período da compra: {shap_val:.4f}")
                elif contrib.get('valor_legivel') not in (None, ''):
                    lines.append(f"  • {feat} = {contrib['valor_legivel']}: {shap_val:.4f}")
                else:
                    lines.append(f"  • Característica textual ({feat[:30]}...): {shap_val:.4f}")
            lines.append("")
        
        # Conclusion
        lines.append("INTERPRETAÇÃO:")
        if razao > 2.0:
            lines.append("  Desvio CRÍTICO: preço observado é mais que o dobro do estimado.")
        elif razao > 1.5:
            lines.append("  Desvio ALTO: preço observado é significativamente superior ao estimado.")
        else:
            lines.append("  Desvio MODERADO: preço observado está acima do esperado.")
        
        lines.append("")
        lines.append("RECOMENDAÇÃO: Requer análise detalhada pelo controle interno/externo.")
        
        return "\n".join(lines)


def load_features_and_vectors(features_path: str, vectors_dir: str,
                              partition: str, vector_type: str) -> Tuple[List[Dict], np.ndarray]:
    """
    Load features and vectors for a partition.
    
    Args:
        features_path: Path to features.jsonl.gz
        vectors_dir: Directory with vectors
        partition: 'train', 'val', or 'test'
        vector_type: 'tfidf' or 'bert'
    
    Returns:
        Tuple of (items, X_text)
    """
    # Load features
    items = []
    with gzip.open(features_path, 'rt', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            if item.get('particao') == partition:
                items.append(item)
    
    # Load vectors
    vectors_path = Path(vectors_dir)
    if vector_type == 'tfidf':
        X_text = sparse.load_npz(vectors_path / f'X_tfidf_{partition}.npz')
        if sparse.issparse(X_text):
            X_text = X_text.toarray()
    else:
        X_text = np.load(vectors_path / f'X_bert_{partition}.npy')
    
    return items, X_text


def explain_alerts_pipeline(alerts_csv: str, features_path: str, vectors_dir: str,
                           model_path: str, output_path: str,
                           max_alerts: Optional[int] = None) -> pd.DataFrame:
    """
    Generate SHAP explanations for all alerts.
    
    Args:
        alerts_csv: Path to alerts CSV (from generate_alerts.py)
        features_path: Path to features.jsonl.gz
        vectors_dir: Directory with text vectors
        model_path: Path to trained model
        output_path: Path to save explained alerts
        max_alerts: Maximum number of alerts to explain (for speed)
    
    Returns:
        DataFrame with alerts + SHAP explanations
    """
    print(f"{'='*60}")
    print("SHAP EXPLAINABILITY GENERATION")
    print(f"{'='*60}\n")
    
    # Load alerts
    print(f"Loading alerts from {alerts_csv}...")
    df_alerts = pd.read_csv(alerts_csv)
    print(f"  Total alerts: {len(df_alerts)}")
    
    if max_alerts and len(df_alerts) > max_alerts:
        print(f"  Limiting to top {max_alerts} by price ratio...")
        df_alerts = df_alerts.nlargest(max_alerts, 'razao_preco')
    
    # Determine model and vector type
    model_name = Path(model_path).stem
    vector_type = 'tfidf' if 'tfidf' in model_name else 'bert'
    
    # Load model
    print(f"\nLoading model: {model_path}")
    if 'rf_' in model_name:
        from train_random_forest import RFPricePredictor
        predictor = RFPricePredictor.load(model_path)
        model = predictor.model
    elif 'xgb_' in model_name:
        from train_xgboost import XGBPricePredictor
        predictor = XGBPricePredictor.load(model_path)
        model = predictor.model
    else:
        raise ValueError(f"SHAP only supported for RF/XGBoost models, not: {model_name}")
    
    # Load features and vectors for test set
    print(f"\nLoading test set features and {vector_type.upper()} vectors...")
    items_test, X_text_test = load_features_and_vectors(
        features_path, vectors_dir, 'test', vector_type
    )
    
    # Build full feature matrix (text + tabular)
    X_tabular_test = predictor._build_tabular_features(items_test, fit=False)
    X_test = np.hstack([X_text_test, X_tabular_test])
    
    print(f"  Feature matrix: {X_test.shape}")
    
    # Build feature names
    if vector_type == 'tfidf':
        # Load vectorizer to get feature names
        vectorizer_path = Path(vectors_dir) / 'tfidf_vectorizer.pkl'
        with open(vectorizer_path, 'rb') as f:
            import pickle
            tfidf_vec = pickle.load(f)
        text_features = [f"tfidf_{i}" for i in range(len(tfidf_vec.get_feature_names_out()))]
    else:
        text_features = [f"bert_dim_{i}" for i in range(X_text_test.shape[1])]
    
    feature_names = text_features + ['log_quantidade', 'catmat_encoded', 'orgao_encoded', 'mes_ordinal']
    print(f"  Total features: {len(feature_names)}")
    
    # Initialize SHAP explainer
    print(f"\n{'='*60}")
    print("INITIALIZING SHAP")
    print(f"{'='*60}")
    
    explainer = SHAPExplainer(model, model_type='tree')
    
    # Use sample of training set as background
    items_train, X_text_train = load_features_and_vectors(
        features_path, vectors_dir, 'train', vector_type
    )
    X_tabular_train = predictor._build_tabular_features(items_train, fit=False)
    X_train = np.hstack([X_text_train, X_tabular_train])
    
    explainer._prepare_explainer(X_train, max_background=100)
    
    # Explain each alert
    print(f"\n{'='*60}")
    print("GENERATING EXPLANATIONS")
    print(f"{'='*60}")
    
    explanations = []
    human_explanations = []
    
    for idx, alert_row in tqdm(df_alerts.iterrows(), total=len(df_alerts), desc="Explaining alerts"):
        # Find corresponding item in test set
        item_id = alert_row['item_id']
        item_idx = next((i for i, item in enumerate(items_test) if item.get('id') == item_id), None)
        
        if item_idx is None:
            print(f"  Warning: Item {item_id} not found in test set, skipping")
            continue
        
        # Get feature vector
        X_instance = X_test[item_idx]
        feature_values = X_instance  # For display
        
        # Generate SHAP explanation
        explanation = explainer.explain_alert(X_instance, feature_names, feature_values, top_k=5)
        
        # Enrich alert with item metadata
        alert_dict = alert_row.to_dict()
        alert_dict.update(items_test[item_idx])
        
        # Generate human explanation
        human_exp = explainer.generate_human_explanation(explanation, alert_dict, feature_names)
        
        explanations.append(explanation)
        human_explanations.append(human_exp)
    
    # Add explanations to dataframe
    df_alerts['shap_explanation'] = [json.dumps(exp) for exp in explanations]
    df_alerts['human_explanation'] = human_explanations
    
    # Save
    print(f"\nSaving explained alerts to {output_path}...")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    df_alerts.to_csv(output_path, index=False)
    
    print(f"✓ {len(df_alerts)} alerts explained and saved")
    
    return df_alerts


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate SHAP explanations for alerts')
    parser.add_argument('--alerts', required=True, help='Path to alerts CSV')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz')
    parser.add_argument('--vectors', default='data/processed')
    parser.add_argument('--model', required=True, help='Path to trained model pickle')
    parser.add_argument('--output', required=True, help='Output path for explained alerts CSV')
    parser.add_argument('--max-alerts', type=int, default=None,
                       help='Max alerts to explain (for speed)')
    args = parser.parse_args()
    
    df_explained = explain_alerts_pipeline(
        alerts_csv=args.alerts,
        features_path=args.features,
        vectors_dir=args.vectors,
        model_path=args.model,
        output_path=args.output,
        max_alerts=args.max_alerts
    )
    
    # Show example
    print(f"\n{'='*60}")
    print("EXAMPLE EXPLANATION (Top Alert)")
    print(f"{'='*60}")
    if len(df_explained) > 0:
        print(df_explained.iloc[0]['human_explanation'])
    
    print(f"\n{'='*60}")
    print("SHAP EXPLAINABILITY COMPLETE")
    print(f"{'='*60}")
