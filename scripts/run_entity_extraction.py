#!/usr/bin/env python3
"""
Run entity extraction on sanitized procurement items.

Extracts canonical nouns and technical specifications from sanitized descriptions.

Usage:
    python scripts/run_entity_extraction.py [--input FILE] [--output FILE]
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.entities import load_and_extract_entities


def main():
    parser = argparse.ArgumentParser(description='Extract entities from sanitized items')
    parser.add_argument('--input', default='data/interim/items_sanitized.jsonl.gz',
                       help='Input sanitized JSONL file (default: data/interim/items_sanitized.jsonl.gz)')
    parser.add_argument('--output', default='data/interim/items_entities.jsonl.gz',
                       help='Output entity-enriched JSONL file (default: data/interim/items_entities.jsonl.gz)')
    args = parser.parse_args()
    
    # Validate input exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"❌ Input file not found: {input_path}")
        print("   Run sanitization first:")
        print("   python scripts/run_sanitization.py")
        sys.exit(1)
    
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")
    print()
    
    # Run extraction
    num_processed, stats = load_and_extract_entities(args.input, args.output)
    
    # Print detailed report
    print(f"\n{'='*60}")
    print("ENTITY EXTRACTION SUMMARY")
    print(f"{'='*60}")
    print(f"Items processed:              {num_processed:,}")
    print(f"Canonical noun coverage:      {stats['pct_with_canonical_noun']:.1f}%")
    print(f"Items with specs:             {stats['pct_with_specs']:.1f}%")
    print(f"Unique canonical nouns:       {stats['unique_canonical_nouns']:,}")
    
    print(f"\nTop 10 canonical nouns:")
    for noun, count in stats['top_10_nouns']:
        pct = 100 * count / num_processed
        print(f"  {noun:<20} {count:>6,} ({pct:>5.1f}%)")
    
    print(f"\nTechnical spec attribute coverage:")
    sorted_specs = sorted(
        stats['spec_attribute_coverage'].items(),
        key=lambda x: -x[1]
    )
    for attr, count in sorted_specs:
        pct = 100 * count / num_processed
        print(f"  {attr:<20} {count:>6,} ({pct:>5.1f}%)")
    
    print(f"\nOutput saved to: {args.output}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
