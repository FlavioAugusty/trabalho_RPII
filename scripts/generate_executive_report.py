#!/usr/bin/env python3
"""
Generate executive summary report from alerts and model metrics.

Usage:
    python scripts/generate_executive_report.py --model xgb_bert
    python scripts/generate_executive_report.py --all-models
"""

import argparse
import json
from pathlib import Path
from datetime import datetime
from collections import Counter
import pandas as pd


def load_alerts(model_name: str) -> pd.DataFrame:
    """Load alerts CSV for a model."""
    alerts_path = Path(f'reports/{model_name}_alerts.csv')
    if not alerts_path.exists():
        print(f"⚠️  Alerts not found: {alerts_path}")
        return pd.DataFrame()
    
    return pd.read_csv(alerts_path)


def load_metrics(model_name: str) -> dict:
    """Load metrics JSON for a model."""
    if 'baseline' in model_name:
        metrics_path = Path('models/baseline_catmat_metrics.json')
    elif 'rf_' in model_name:
        metrics_path = Path('models/rf_metrics.json')
    elif 'xgb_' in model_name:
        metrics_path = Path('models/xgb_metrics.json')
    else:
        return {}
    
    if not metrics_path.exists():
        return {}
    
    with open(metrics_path) as f:
        all_metrics = json.load(f)
    
    # Extract relevant key (e.g., 'xgb_bert_test')
    key = f"{model_name}_test"
    return all_metrics.get(key, {})


def load_thresholds(model_name: str) -> dict:
    """Load thresholds JSON for a model."""
    thresholds_path = Path(f'reports/{model_name}_thresholds.json')
    if not thresholds_path.exists():
        return {}
    
    with open(thresholds_path) as f:
        return json.load(f)


def generate_summary(model_name: str) -> dict:
    """Generate summary statistics for a model."""
    alerts = load_alerts(model_name)
    metrics = load_metrics(model_name)
    thresholds = load_thresholds(model_name)
    
    if alerts.empty:
        return {
            'model': model_name,
            'status': 'no_alerts',
            'total_alerts': 0
        }
    
    # Alert counts
    severity_counts = alerts['severity'].value_counts().to_dict()
    
    # Top violators (by CATMAT)
    top_catmat = alerts['catmat'].value_counts().head(5).to_dict()
    
    # Top violators (by orgao)
    top_orgao = alerts.get('orgao_cnpj', pd.Series()).value_counts().head(5).to_dict()
    
    # Price ratio statistics
    price_ratio_stats = {
        'mean': float(alerts['price_ratio'].mean()),
        'median': float(alerts['price_ratio'].median()),
        'p95': float(alerts['price_ratio'].quantile(0.95)),
        'max': float(alerts['price_ratio'].max())
    }
    
    # Estimated overcost (simplified - needs quantity data)
    total_overcost = (
        (alerts['observed_price'] - alerts['predicted_price']) * 
        alerts.get('quantidade', 1.0)  # Fallback to 1 if missing
    ).sum()
    
    return {
        'model': model_name,
        'status': 'ok',
        'total_alerts': len(alerts),
        'severity_breakdown': severity_counts,
        'top_catmat': top_catmat,
        'top_orgao': top_orgao if top_orgao else {},
        'price_ratio_stats': price_ratio_stats,
        'estimated_overcost_brl': float(total_overcost),
        'metrics': metrics,
        'thresholds': thresholds
    }


def format_report(summaries: list[dict], output_format: str = 'text') -> str:
    """Format summary into human-readable report."""
    if output_format == 'json':
        return json.dumps({
            'timestamp': datetime.utcnow().isoformat(),
            'models': summaries
        }, indent=2)
    
    # Text format
    lines = []
    lines.append("="*80)
    lines.append("RELATÓRIO EXECUTIVO - DETECÇÃO DE SOBREPREÇO")
    lines.append("="*80)
    lines.append(f"Data: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append("")
    
    for summary in summaries:
        model = summary['model']
        lines.append(f"\n{'─'*80}")
        lines.append(f"Modelo: {model.upper()}")
        lines.append(f"{'─'*80}")
        
        if summary['status'] != 'ok':
            lines.append("⚠️  Alertas não disponíveis para este modelo")
            continue
        
        # Overview
        lines.append(f"\n📊 RESUMO GERAL:")
        lines.append(f"  Total de alertas: {summary['total_alerts']:,}")
        
        severity = summary.get('severity_breakdown', {})
        lines.append(f"  Críticos: {severity.get('critical', 0):,}")
        lines.append(f"  Altos: {severity.get('high', 0):,}")
        lines.append(f"  Moderados: {severity.get('moderate', 0):,}")
        
        # Price ratios
        ratios = summary.get('price_ratio_stats', {})
        lines.append(f"\n💰 RAZÃO DE PREÇO (observado / predito):")
        lines.append(f"  Média: {ratios.get('mean', 0):.2f}x")
        lines.append(f"  Mediana: {ratios.get('median', 0):.2f}x")
        lines.append(f"  P95: {ratios.get('p95', 0):.2f}x")
        lines.append(f"  Máximo: {ratios.get('max', 0):.2f}x")
        
        # Overcost
        overcost = summary.get('estimated_overcost_brl', 0)
        lines.append(f"\n💸 SOBRECUSTO ESTIMADO:")
        lines.append(f"  R$ {overcost:,.2f}")
        lines.append(f"  (estimativa simplificada, verificar quantidades reais)")
        
        # Top categories
        top_catmat = summary.get('top_catmat', {})
        if top_catmat:
            lines.append(f"\n🏷️  TOP 5 CATEGORIAS CATMAT:")
            for catmat, count in list(top_catmat.items())[:5]:
                lines.append(f"  {catmat}: {count} alertas")
        
        # Top agencies
        top_orgao = summary.get('top_orgao', {})
        if top_orgao:
            lines.append(f"\n🏛️  TOP 5 ÓRGÃOS:")
            for orgao, count in list(top_orgao.items())[:5]:
                lines.append(f"  {orgao}: {count} alertas")
        
        # Model metrics
        metrics = summary.get('metrics', {})
        if metrics:
            lines.append(f"\n📈 PERFORMANCE DO MODELO (test set):")
            lines.append(f"  MAE (log): {metrics.get('mae_log', 0):.4f}")
            lines.append(f"  RMSE (log): {metrics.get('rmse_log', 0):.4f}")
            lines.append(f"  R_i mediano: {metrics.get('price_ratio_median', 0):.3f}x")
        
        # Thresholds
        thresholds = summary.get('thresholds', {})
        if thresholds:
            lines.append(f"\n⚙️  THRESHOLDS CALIBRADOS:")
            lines.append(f"  P90: {thresholds.get('p90', 0):.3f}x (moderate)")
            lines.append(f"  P95: {thresholds.get('p95', 0):.3f}x (high)")
            lines.append(f"  P99: {thresholds.get('p99', 0):.3f}x (critical)")
    
    # Footer
    lines.append(f"\n{'='*80}")
    lines.append("RECOMENDAÇÕES:")
    lines.append("1. Priorizar alertas 'critical' para auditoria imediata")
    lines.append("2. Investigar categorias CATMAT com mais alertas (possível padrão)")
    lines.append("3. Verificar órgãos recorrentes (capacidade técnica de compra)")
    lines.append("4. Consultar explanações SHAP para contexto adicional")
    lines.append(f"{'='*80}\n")
    
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(
        description='Generate executive summary report from alerts'
    )
    parser.add_argument('--model', default='xgb_bert',
                       help='Model name (default: xgb_bert)')
    parser.add_argument('--all-models', action='store_true',
                       help='Generate report for all models')
    parser.add_argument('--format', choices=['text', 'json'], default='text',
                       help='Output format')
    parser.add_argument('--output', type=Path,
                       help='Output file (default: stdout)')
    args = parser.parse_args()
    
    # Determine models to process
    if args.all_models:
        models = [
            'baseline_catmat',
            'rf_tfidf', 'rf_bert',
            'xgb_tfidf', 'xgb_bert'
        ]
    else:
        models = [args.model]
    
    # Generate summaries
    print("📋 Gerando relatório executivo...")
    summaries = []
    for model in models:
        print(f"  Processando: {model}")
        summary = generate_summary(model)
        summaries.append(summary)
    
    # Format report
    report = format_report(summaries, output_format=args.format)
    
    # Output
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"\n✓ Relatório salvo: {args.output}")
    else:
        print("\n" + report)
    
    # Also save JSON version for programmatic access
    if args.format == 'text' and not args.output:
        json_path = Path('reports/executive_summary.json')
        with open(json_path, 'w') as f:
            json.dump({
                'timestamp': datetime.utcnow().isoformat(),
                'models': summaries
            }, f, indent=2)
        print(f"✓ JSON salvo: {json_path}")


if __name__ == '__main__':
    main()
