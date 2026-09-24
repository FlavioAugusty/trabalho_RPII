#!/usr/bin/env python3
"""
Run lexical sanitization on raw procurement items.

This script processes all items from data/raw/compras_itens_contratacao/ and
outputs sanitized token lists to data/interim/items_sanitized.jsonl.gz.

Usage:
    python scripts/run_sanitization.py [--no-spelling-correction] [--spacy-model MODEL]
    
Options:
    --no-spelling-correction  Skip Levenshtein-based spelling correction (faster)
    --spacy-model MODEL       spaCy model to use (default: pt_core_news_sm)
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from preprocessing.sanitization import load_and_sanitize_items


def main():
    parser = argparse.ArgumentParser(description='Run lexical sanitization on raw items')
    parser.add_argument('--no-spelling-correction', action='store_true',
                       help='Skip spelling correction (faster, less accurate)')
    parser.add_argument('--spacy-model', default='pt_core_news_sm',
                       help='spaCy Portuguese model (default: pt_core_news_sm)')
    parser.add_argument('--input-dir', default='data/raw/compras_itens_contratacao',
                       help='Input directory with raw JSONL files')
    parser.add_argument('--output-file', default='data/interim/items_sanitized.jsonl.gz',
                       help='Output sanitized JSONL file')
    args = parser.parse_args()
    
    # Validate input directory exists
    input_path = Path(args.input_dir)
    if not input_path.exists():
        print(f"❌ Input directory not found: {input_path}")
        print("   Run data ingestion scripts first:")
        print("   python scripts/download_compras_itens.py --meses 12 --ate 2026-04")
        sys.exit(1)
    
    # Check for JSONL files. Os arquivos ficam em subdiretorios por classe
    # CATMAT (classe_7510/2025-05.jsonl.gz), por isso a busca e recursiva.
    jsonl_files = list(input_path.rglob('*.jsonl.gz'))
    if not jsonl_files:
        print(f"❌ No JSONL.gz files found in {input_path}")
        sys.exit(1)
    
    print(f"Found {len(jsonl_files)} input files")
    print(f"Spelling correction: {'disabled' if args.no_spelling_correction else 'enabled'}")
    print(f"spaCy model: {args.spacy_model}")
    print()
    
    # Run sanitization
    num_processed, stats = load_and_sanitize_items(
        input_path=str(input_path),
        output_path=args.output_file,
        build_vocab=not args.no_spelling_correction,
        correct_spelling=not args.no_spelling_correction
    )
    
    print(f"\n{'='*60}")
    print("SANITIZATION SUMMARY")
    print(f"{'='*60}")
    print(f"Items processed:           {num_processed:,}")
    print(f"Token reduction:           {stats['token_reduction_pct']:.1f}%")
    print(f"Vocabulary reduction:      {stats['vocab_reduction_pct']:.1f}%")
    print(f"Avg tokens/item (before):  {stats['avg_tokens_per_text_raw']:.1f}")
    print(f"Avg tokens/item (after):   {stats['avg_tokens_per_text_clean']:.1f}")
    print(f"\nOutput saved to: {args.output_file}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
