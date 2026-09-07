"""
Prefect workflow for automated overpricing detection pipeline.

Orchestrates the complete end-to-end pipeline:
1. Data ingestion (incremental downloads)
2. Preprocessing (sanitization → entities → normalization → deflation)
3. Feature engineering
4. Vectorization (TF-IDF + BERT)
5. Model training (baseline + 4 ML models)
6. Alert generation
7. SHAP explainability

Designed for monthly execution with incremental data updates.
"""

from prefect import flow, task
from prefect.task_runners import SequentialTaskRunner
from pathlib import Path
from datetime import datetime
from typing import Dict, List
import json


@task(name="Download IPCA Data", retries=2)
def download_ipca():
    """Download IPCA index from BCB API."""
    import subprocess
    
    print("Downloading IPCA data...")
    result = subprocess.run(
        ['python', 'scripts/download_ipca.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"IPCA download failed: {result.stderr}")
    
    print("✓ IPCA data downloaded")
    return {'status': 'success', 'output': result.stdout}


@task(name="Download CATMAT Catalog", retries=2)
def download_catalog():
    """Download CATMAT catalog and UASG data."""
    import subprocess
    
    print("Downloading CATMAT catalog...")
    result = subprocess.run(
        ['python', 'scripts/download_compras_catalogo.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Catalog download failed: {result.stderr}")
    
    print("✓ Catalog downloaded")
    return {'status': 'success', 'output': result.stdout}


@task(name="Download Procurement Items", retries=2)
def download_items(months: int = 1, until_month: str = None):
    """
    Download procurement items (incremental).
    
    Args:
        months: Number of months to download (default: 1 for incremental)
        until_month: End month in YYYY-MM format (default: current month)
    """
    import subprocess
    
    print(f"Downloading procurement items ({months} month(s))...")
    
    cmd = ['python', 'scripts/download_compras_itens.py', '--meses', str(months)]
    if until_month:
        cmd.extend(['--ate', until_month])
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"Items download failed: {result.stderr}")
    
    print("✓ Procurement items downloaded")
    return {'status': 'success', 'output': result.stdout}


@task(name="Run Sanitization")
def run_sanitization():
    """Run lexical sanitization."""
    import subprocess
    
    print("Running sanitization...")
    result = subprocess.run(
        ['python', 'scripts/run_sanitization.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Sanitization failed: {result.stderr}")
    
    print("✓ Sanitization complete")
    return {'status': 'success', 'output': result.stdout}


@task(name="Run Entity Extraction")
def run_entity_extraction():
    """Run entity extraction."""
    import subprocess
    
    print("Running entity extraction...")
    result = subprocess.run(
        ['python', 'scripts/run_entity_extraction.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Entity extraction failed: {result.stderr}")
    
    print("✓ Entity extraction complete")
    return {'status': 'success', 'output': result.stdout}


@task(name="Run Normalization")
def run_normalization():
    """Run unit normalization and IPCA deflation."""
    import subprocess
    
    print("Running normalization...")
    result = subprocess.run(
        ['python', 'scripts/run_normalization.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Normalization failed: {result.stderr}")
    
    print("✓ Normalization complete")
    return {'status': 'success', 'output': result.stdout}


@task(name="Run Feature Engineering")
def run_feature_engineering(skip_db: bool = False):
    """Run feature engineering and optionally load to database."""
    import subprocess
    
    print("Running feature engineering...")
    
    cmd = ['python', 'scripts/run_feature_engineering.py']
    if skip_db:
        cmd.append('--skip-db')
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"Feature engineering failed: {result.stderr}")
    
    print("✓ Feature engineering complete")
    return {'status': 'success', 'output': result.stdout}


@task(name="Run TF-IDF Vectorization")
def run_tfidf_vectorization():
    """Run TF-IDF vectorization."""
    import subprocess
    
    print("Running TF-IDF vectorization...")
    result = subprocess.run(
        ['python', 'src/features/vectorize_tfidf.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"TF-IDF vectorization failed: {result.stderr}")
    
    print("✓ TF-IDF vectorization complete")
    return {'status': 'success', 'output': result.stdout}


@task(name="Run BERT Vectorization")
def run_bert_vectorization():
    """Run BERTimbau embedding."""
    import subprocess
    
    print("Running BERT vectorization...")
    result = subprocess.run(
        ['python', 'src/features/vectorize_bert.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"BERT vectorization failed: {result.stderr}")
    
    print("✓ BERT vectorization complete")
    return {'status': 'success', 'output': result.stdout}


@task(name="Train Baseline Model")
def train_baseline():
    """Train CATMAT median baseline."""
    import subprocess
    
    print("Training baseline model...")
    result = subprocess.run(
        ['python', 'src/models/baseline_catmat.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Baseline training failed: {result.stderr}")
    
    print("✓ Baseline model trained")
    return {'status': 'success', 'output': result.stdout}


@task(name="Train Random Forest Models")
def train_random_forest():
    """Train RF_TFIDF and RF_BERT."""
    import subprocess
    
    print("Training Random Forest models...")
    result = subprocess.run(
        ['python', 'src/models/train_random_forest.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"RF training failed: {result.stderr}")
    
    print("✓ Random Forest models trained")
    return {'status': 'success', 'output': result.stdout}


@task(name="Train XGBoost Models")
def train_xgboost():
    """Train XGB_TFIDF and XGB_BERT."""
    import subprocess
    
    print("Training XGBoost models...")
    result = subprocess.run(
        ['python', 'src/models/train_xgboost.py'],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"XGBoost training failed: {result.stderr}")
    
    print("✓ XGBoost models trained")
    return {'status': 'success', 'output': result.stdout}


@task(name="Generate Alerts")
def generate_alerts(model: str = 'xgb_bert'):
    """
    Generate overpricing alerts.
    
    Args:
        model: Model to use ('baseline_catmat', 'rf_tfidf', 'rf_bert', 'xgb_tfidf', 'xgb_bert')
    """
    import subprocess
    
    print(f"Generating alerts with {model}...")
    result = subprocess.run(
        ['python', 'src/models/generate_alerts.py', '--model', model],
        capture_output=True,
        text=True
    )
    
    if result.returncode != 0:
        raise RuntimeError(f"Alert generation failed: {result.stderr}")
    
    print(f"✓ Alerts generated with {model}")
    return {'status': 'success', 'model': model, 'output': result.stdout}


@task(name="Generate SHAP Explanations")
def generate_shap_explanations(model: str = 'xgb_bert', max_alerts: int = 100):
    """
    Generate SHAP explanations for alerts.
    
    Args:
        model: Model used for alerts
        max_alerts: Max alerts to explain
    """
    import subprocess
    
    print(f"Generating SHAP explanations for {model} alerts...")
    
    alerts_csv = f"reports/{model}_alerts.csv"
    model_pkl = f"models/{model}.pkl"
    output_csv = f"reports/{model}_alerts_explained.csv"
    
    result = subprocess.run([
        'python', 'src/models/explain_shap.py',
        '--alerts', alerts_csv,
        '--model', model_pkl,
        '--output', output_csv,
        '--max-alerts', str(max_alerts)
    ], capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"SHAP explanation failed: {result.stderr}")
    
    print(f"✓ SHAP explanations generated")
    return {'status': 'success', 'output': result.stdout}


@flow(name="Overpricing Detection Pipeline", 
      task_runner=SequentialTaskRunner(),
      log_prints=True)
def overpricing_pipeline(
    incremental: bool = True,
    months_to_download: int = 1,
    skip_ingestion: bool = False,
    skip_training: bool = False,
    model_for_alerts: str = 'xgb_bert',
    max_shap_alerts: int = 100
):
    """
    Complete overpricing detection pipeline.
    
    Args:
        incremental: If True, only download new data (default: True for production)
        months_to_download: Number of months to download if incremental (default: 1)
        skip_ingestion: Skip data download (use existing data)
        skip_training: Skip model training (use existing models)
        model_for_alerts: Model to use for final alerts ('xgb_bert' recommended)
        max_shap_alerts: Max alerts to explain with SHAP (for performance)
    """
    print("="*60)
    print("OVERPRICING DETECTION PIPELINE")
    print("="*60)
    print(f"Mode: {'Incremental' if incremental else 'Full'}")
    print(f"Model for alerts: {model_for_alerts}")
    print()
    
    results = {}
    
    # Phase 1: Data Ingestion
    if not skip_ingestion:
        print("\n[PHASE 1: DATA INGESTION]")
        results['ipca'] = download_ipca()
        results['catalog'] = download_catalog()
        
        if incremental:
            results['items'] = download_items(months=months_to_download)
        else:
            results['items'] = download_items(months=12)  # Full year
    
    # Phase 2: Preprocessing
    print("\n[PHASE 2: PREPROCESSING]")
    results['sanitization'] = run_sanitization()
    results['entities'] = run_entity_extraction()
    results['normalization'] = run_normalization()
    
    # Phase 3: Feature Engineering
    print("\n[PHASE 3: FEATURE ENGINEERING]")
    results['features'] = run_feature_engineering(skip_db=False)
    
    # Phase 4: Vectorization
    print("\n[PHASE 4: VECTORIZATION]")
    results['tfidf'] = run_tfidf_vectorization()
    results['bert'] = run_bert_vectorization()
    
    # Phase 5: Model Training
    if not skip_training:
        print("\n[PHASE 5: MODEL TRAINING]")
        results['baseline'] = train_baseline()
        results['rf'] = train_random_forest()
        results['xgboost'] = train_xgboost()
    
    # Phase 6: Alert Generation
    print("\n[PHASE 6: ALERT GENERATION]")
    results['alerts'] = generate_alerts(model=model_for_alerts)
    
    # Phase 7: Explainability
    print("\n[PHASE 7: EXPLAINABILITY]")
    if model_for_alerts != 'baseline_catmat':  # SHAP only for ML models
        results['shap'] = generate_shap_explanations(
            model=model_for_alerts,
            max_alerts=max_shap_alerts
        )
    
    # Summary
    print("\n" + "="*60)
    print("PIPELINE EXECUTION COMPLETE")
    print("="*60)
    
    # Save execution summary
    summary = {
        'timestamp': datetime.utcnow().isoformat(),
        'mode': 'incremental' if incremental else 'full',
        'model_used': model_for_alerts,
        'phases_completed': list(results.keys()),
        'status': 'success'
    }
    
    summary_path = Path('reports') / f'pipeline_run_{datetime.utcnow().strftime("%Y%m%d_%H%M%S")}.json'
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\nExecution summary saved to: {summary_path}")
    
    return summary


# Convenience flows for specific use cases

@flow(name="Incremental Update", log_prints=True)
def incremental_update_flow():
    """
    Incremental pipeline for monthly updates.
    Downloads only new month's data, retrains models, generates new alerts.
    """
    return overpricing_pipeline(
        incremental=True,
        months_to_download=1,
        skip_ingestion=False,
        skip_training=False,
        model_for_alerts='xgb_bert'
    )


@flow(name="Alert Generation Only", log_prints=True)
def alert_generation_flow(model: str = 'xgb_bert'):
    """
    Generate alerts using existing data and models.
    Useful for testing different alert thresholds.
    """
    return overpricing_pipeline(
        incremental=True,
        skip_ingestion=True,
        skip_training=True,
        model_for_alerts=model
    )


@flow(name="Full Rebuild", log_prints=True)
def full_rebuild_flow():
    """
    Full pipeline rebuild from scratch.
    Downloads 12 months of data, trains all models, generates alerts.
    """
    return overpricing_pipeline(
        incremental=False,
        months_to_download=12,
        skip_ingestion=False,
        skip_training=False,
        model_for_alerts='xgb_bert'
    )


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run overpricing detection pipeline')
    parser.add_argument('--mode', choices=['incremental', 'alerts-only', 'full'],
                       default='incremental',
                       help='Pipeline execution mode')
    parser.add_argument('--model', default='xgb_bert',
                       help='Model for alert generation')
    args = parser.parse_args()
    
    if args.mode == 'incremental':
        incremental_update_flow()
    elif args.mode == 'alerts-only':
        alert_generation_flow(model=args.model)
    elif args.mode == 'full':
        full_rebuild_flow()
