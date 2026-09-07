#!/usr/bin/env python3
"""
Initialize the PostgreSQL database schema for the overpricing detection system.

This script creates all tables with proper indexes and constraints.
Run this once before executing the pipeline.

Usage:
    python scripts/init_database.py [--drop]
    
Options:
    --drop  Drop existing tables before creating (DANGEROUS - deletes all data)
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from database import create_all_tables, get_engine, Base


def main():
    parser = argparse.ArgumentParser(description='Initialize database schema')
    parser.add_argument('--drop', action='store_true', 
                       help='Drop existing tables before creating (DANGEROUS)')
    parser.add_argument('--echo', action='store_true',
                       help='Echo SQL statements (verbose)')
    args = parser.parse_args()
    
    if args.drop:
        confirm = input("⚠️  This will DELETE ALL DATA. Type 'yes' to confirm: ")
        if confirm.lower() != 'yes':
            print("Aborted.")
            return
    
    print("Connecting to database...")
    engine = get_engine(echo=args.echo)
    
    print(f"Creating database schema ({len(Base.metadata.tables)} tables)...")
    create_all_tables(engine, drop_existing=args.drop)
    
    # Verify tables exist
    from sqlalchemy import inspect
    inspector = inspect(engine)
    tables = inspector.get_table_names()
    
    print(f"\n✓ Database initialized successfully!")
    print(f"  Tables created: {len(tables)}")
    for table in sorted(tables):
        columns = inspector.get_columns(table)
        indexes = inspector.get_indexes(table)
        print(f"    - {table}: {len(columns)} columns, {len(indexes)} indexes")
    
    print("\nNext steps:")
    print("  1. Load IPCA data: python scripts/load_ipca_to_db.py")
    print("  2. Load CATMAT catalog: python scripts/load_catmat_to_db.py")
    print("  3. Run preprocessing pipeline: python scripts/run_preprocessing.py")


if __name__ == '__main__':
    main()
