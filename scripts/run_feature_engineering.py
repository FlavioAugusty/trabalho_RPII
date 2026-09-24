#!/usr/bin/env python3
"""
Run complete feature engineering pipeline:
1. Build features from preprocessed data
2. Load into PostgreSQL database

Usage:
    python scripts/run_feature_engineering.py [--skip-db]
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from features.build_features import load_and_build_features
from features.load_to_database import DatabaseLoader


def main():
    parser = argparse.ArgumentParser(description='Run feature engineering and database load')
    parser.add_argument('--input', default='data/interim/items_normalized.jsonl.gz',
                       help='Input preprocessed JSONL file (from Task 4)')
    parser.add_argument('--output', default='data/processed/features.jsonl.gz',
                       help='Output features JSONL file')
    parser.add_argument('--train-start', default='2025-05',
                       help='Training start month (YYYY-MM)')
    parser.add_argument('--train-end', default='2026-01',
                       help='Training end month (YYYY-MM)')
    parser.add_argument('--val-start', default='2026-02',
                       help='Validation start month (YYYY-MM)')
    parser.add_argument('--val-end', default='2026-03',
                       help='Validation end month (YYYY-MM)')
    parser.add_argument('--test-start', default='2026-04',
                       help='Test start month (YYYY-MM)')
    parser.add_argument('--test-end', default='2026-04',
                       help='Test end month (YYYY-MM)')
    parser.add_argument('--skip-db', action='store_true',
                       help='Skip database loading (features file only)')
    parser.add_argument('--ipca', default='data/raw/ipca/serie_completa.csv',
                       help='IPCA data file (CSV nativo do BCB/SGS 433)')
    parser.add_argument('--catalog', default='data/raw/compras_catalogo',
                       help='CATMAT catalog directory')
    args = parser.parse_args()
    
    # Validate input
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}")
        print("   Run preprocessing pipeline first:")
        print("   python scripts/run_normalization.py")
        sys.exit(1)
    
    print(f"{'='*60}")
    print("FEATURE ENGINEERING PIPELINE")
    print(f"{'='*60}")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print()
    print("Temporal partitioning:")
    print(f"  Train: {args.train_start} to {args.train_end}")
    print(f"  Val:   {args.val_start} to {args.val_end}")
    print(f"  Test:  {args.test_start} to {args.test_end}")
    print()
    
    # Step 1: Build features
    print(f"{'='*60}")
    print("STEP 1: BUILD FEATURES")
    print(f"{'='*60}")
    
    num_items, stats = load_and_build_features(
        input_path=args.input,
        output_path=args.output,
        train_months=(args.train_start, args.train_end),
        val_months=(args.val_start, args.val_end),
        test_months=(args.test_start, args.test_end)
    )
    
    print(f"\n✓ Feature engineering complete:")
    print(f"  Total items:      {stats['total_items']:,}")
    print(f"  Train set:        {stats['partition_counts'].get('train', 0):,} ({stats['partition_percentages'].get('train', 0):.1f}%)")
    print(f"  Validation set:   {stats['partition_counts'].get('val', 0):,} ({stats['partition_percentages'].get('val', 0):.1f}%)")
    print(f"  Test set:         {stats['partition_counts'].get('test', 0):,} ({stats['partition_percentages'].get('test', 0):.1f}%)")
    
    # Step 2: Load to database (optional)
    if not args.skip_db:
        print(f"\n{'='*60}")
        print("STEP 2: LOAD TO DATABASE")
        print(f"{'='*60}")
        
        try:
            loader = DatabaseLoader()
            
            # Load reference data
            if Path(args.ipca).exists():
                loader.load_ipca(args.ipca)
            else:
                print(f"⚠️  IPCA file not found: {args.ipca}")
            
            if Path(args.catalog).exists():
                loader.load_catmat(args.catalog)
                loader.load_agencies(args.catalog)
            else:
                print(f"⚠️  Catalog not found: {args.catalog}")
            
            # Load items
            loader.load_items(args.output)
            
            # Stats
            db_stats = loader.get_load_stats()
            
            print(f"\n✓ Database load complete:")
            print(f"  IPCA records:     {db_stats.get('ipca_records', 0):,}")
            print(f"  CATMAT records:   {db_stats.get('catmat_records', 0):,}")
            print(f"  Agency records:   {db_stats.get('agency_records', 0):,}")
            print(f"  Item records:     {db_stats.get('item_records', 0):,}")
            print(f"    - Train:        {db_stats.get('train_items', 0):,}")
            print(f"    - Val:          {db_stats.get('val_items', 0):,}")
            print(f"    - Test:         {db_stats.get('test_items', 0):,}")
            
            loader.close()
        
        except Exception as e:
            print(f"\n❌ Database load failed: {e}")
            print("   Ensure PostgreSQL is running and DATABASE_URL is set correctly")
            print("   Features file was still created successfully at:", args.output)
    
    # Final summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"✓ Features saved to: {args.output}")
    if not args.skip_db:
        print(f"✓ Data loaded to PostgreSQL")
    
    print(f"\nTarget variable statistics (train set):")
    if 'train_log_price_stats' in stats:
        log_stats = stats['train_log_price_stats']
        print(f"  log(1+price) mean: {log_stats['mean']:.4f}")
        print(f"  log(1+price) std:  {log_stats['std']:.4f}")
    
    print(f"\nNext steps:")
    print(f"  1. Run vectorization: python scripts/run_tfidf_vectorization.py")
    print(f"  2. Run vectorization: python scripts/run_bert_vectorization.py")
    print(f"  3. Train models: python scripts/train_models.py")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
