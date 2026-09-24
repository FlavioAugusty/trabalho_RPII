#!/usr/bin/env python3
"""
Run unit normalization and IPCA deflation on entity-enriched items.

This script:
1. Normalizes heterogeneous units to canonical forms
2. Deflates prices to a common base date using IPCA

Usage:
    python scripts/run_normalization.py [--base-month YYYY-MM]
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.units import load_and_normalize_units
from preprocessing.deflation import load_and_deflate


def main():
    parser = argparse.ArgumentParser(description='Run unit normalization and IPCA deflation')
    parser.add_argument('--input', default='data/interim/items_entities.jsonl.gz',
                       help='Input entity-enriched JSONL file')
    parser.add_argument('--output', default='data/interim/items_normalized.jsonl.gz',
                       help='Output normalized & deflated JSONL file')
    parser.add_argument('--catalog', default='data/raw/compras_catalogo/unidade_fornecimento_completo.jsonl.gz',
                       help='CATMAT unit catalog (optional)')
    parser.add_argument('--ipca', default='data/raw/ipca/serie_completa.csv',
                       help='IPCA series file (CSV nativo do BCB/SGS 433)')
    parser.add_argument('--base-month', default='2026-04',
                       help='Base month for deflation (YYYY-MM, default: 2026-04)')
    args = parser.parse_args()
    
    # Validate inputs
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}")
        print("   Run entity extraction first:")
        print("   python scripts/run_entity_extraction.py")
        sys.exit(1)
    
    ipca_path = Path(args.ipca)
    if not ipca_path.exists():
        print(f"❌ IPCA file not found: {ipca_path}")
        print("   Run IPCA download first:")
        print("   python scripts/download_ipca.py")
        sys.exit(1)
    
    catalog_path = Path(args.catalog) if Path(args.catalog).exists() else None
    
    print(f"Input:      {args.input}")
    print(f"Output:     {args.output}")
    print(f"Catalog:    {catalog_path or '(not found, using defaults)'}")
    print(f"IPCA:       {args.ipca}")
    print(f"Base month: {args.base_month}")
    print()
    
    # Step 1: Unit normalization
    print(f"{'='*60}")
    print("STEP 1: UNIT NORMALIZATION")
    print(f"{'='*60}")
    
    temp_units_file = 'data/interim/items_units_normalized.jsonl.gz'
    num_units, stats_units = load_and_normalize_units(
        input_path=args.input,
        output_path=temp_units_file,
        catalog_path=str(catalog_path) if catalog_path else None
    )
    
    print(f"\n✓ Unit normalization complete:")
    print(f"  Items processed:     {stats_units['total_items']:,}")
    print(f"  Normalization rate:  {stats_units['normalization_rate']:.1f}%")
    print(f"  Embedded detection:  {stats_units['embedded_detection_rate']:.1f}%")
    print(f"  Items after filter:  {stats_units['items_after_filter']:,}")
    
    # Step 2: IPCA deflation
    print(f"\n{'='*60}")
    print("STEP 2: IPCA DEFLATION")
    print(f"{'='*60}")
    
    num_deflated, stats_deflation = load_and_deflate(
        input_path=temp_units_file,
        output_path=args.output,
        ipca_path=args.ipca,
        base_month=args.base_month
    )
    
    print(f"\n✓ Deflation complete:")
    print(f"  Items processed:     {stats_deflation['total_items']:,}")
    print(f"  Deflation rate:      {stats_deflation['deflation_rate']:.1f}%")
    print(f"  Months covered:      {stats_deflation['months_covered']}")
    print(f"  Deflation factor:    {stats_deflation['avg_deflation_factor']:.4f} (avg)")
    print(f"  Items after filter:  {stats_deflation['items_after_filter']:,}")
    
    # Final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Input items:          {stats_units['total_items']:,}")
    print(f"After unit norm:      {stats_units['items_after_filter']:,} ({stats_units['filter_rate']:.1f}%)")
    print(f"After deflation:      {stats_deflation['items_after_filter']:,} ({stats_deflation['filter_rate']:.1f}%)")
    
    # Calculate overall pipeline retention
    if stats_units['total_items'] > 0:
        overall_retention = 100 * stats_deflation['items_after_filter'] / stats_units['total_items']
        print(f"Overall retention:    {overall_retention:.1f}%")
    
    print(f"\n📁 Output saved to: {args.output}")
    
    # Show normalized unit distribution
    print(f"\nNormalized unit distribution (top 5):")
    unit_dist = stats_units['normalized_unit_distribution']
    for unit, count in list(unit_dist.items())[:5]:
        pct = 100 * count / stats_units['total_items']
        print(f"  {unit:<15} {count:>6,} ({pct:>5.1f}%)")
    
    # Show month distribution
    print(f"\nMonth distribution (last 12):")
    month_dist = stats_deflation['month_distribution']
    for month, count in sorted(month_dist.items())[-12:]:
        pct = 100 * count / stats_deflation['total_items']
        print(f"  {month}  {count:>6,} ({pct:>5.1f}%)")
    
    print(f"\n{'='*60}")
    print("✓ Preprocessing pipeline (Tasks 2-4) complete!")
    print("Next: Feature engineering (Task 5)")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
