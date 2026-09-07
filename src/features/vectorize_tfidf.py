"""
TF-IDF vectorization pipeline for procurement item descriptions.

Implements lexical sparse representation using character n-grams (Section 4.3 of paper).
This captures literal similarity and handles typos/abbreviations common in procurement text.

Configuration (per paper methodology):
- Character n-grams (3-5): captures subword patterns
- max_features=10000: balance between coverage and computational cost
- min_df=2: remove hapax legomena (single-occurrence terms)
- Fit on training set only to prevent data leakage
- Concatenated text: tokens_limpos + substantivo_canonico + especificacao_tecnica

Output: Sparse CSR matrices saved as .npz files
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm


class TFIDFVectorizer:
    """
    TF-IDF vectorization with character n-grams for procurement text.
    """
    
    def __init__(self, max_features: int = 10000, ngram_range: Tuple[int, int] = (3, 5),
                 min_df: int = 2):
        """
        Initialize TF-IDF vectorizer with parameters from paper.
        
        Args:
            max_features: Maximum vocabulary size (default: 10000)
            ngram_range: Character n-gram range (default: (3, 5))
            min_df: Minimum document frequency (default: 2)
        """
        self.vectorizer = TfidfVectorizer(
            analyzer='char',  # Character-level (handles typos better)
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            lowercase=True,
            dtype=np.float32  # Save memory
        )
        self.fitted = False
    
    def _build_text(self, item: Dict) -> str:
        """
        Build concatenated text from item features.
        
        Concatenates:
        - tokens_limpos (sanitized tokens)
        - substantivo_canonico (core noun)
        - especificacao_tecnica values (technical attributes)
        
        Args:
            item: Feature dictionary
        
        Returns:
            Concatenated text string
        """
        parts = []
        
        # Sanitized tokens
        tokens = item.get('tokens_limpos', [])
        if tokens:
            parts.append(' '.join(tokens))
        
        # Canonical noun
        substantivo = item.get('substantivo_canonico', '')
        if substantivo:
            parts.append(substantivo)
        
        # Technical specifications
        specs = item.get('especificacao_tecnica', {})
        if specs:
            # Add all spec values
            for value in specs.values():
                if value:
                    parts.append(str(value))
        
        return ' '.join(parts)
    
    def fit(self, items: List[Dict]):
        """
        Fit TF-IDF vectorizer on training data.
        
        Args:
            items: List of feature dictionaries (MUST be training set only)
        """
        print("Building text corpus for TF-IDF fitting...")
        texts = [self._build_text(item) for item in tqdm(items, desc="Building texts")]
        
        print(f"Fitting TF-IDF vectorizer on {len(texts)} documents...")
        self.vectorizer.fit(texts)
        self.fitted = True
        
        # Stats
        vocab_size = len(self.vectorizer.vocabulary_)
        print(f"✓ TF-IDF fitted:")
        print(f"  Vocabulary size: {vocab_size:,}")
        print(f"  N-gram range: {self.vectorizer.ngram_range}")
        print(f"  Max features: {self.vectorizer.max_features}")
    
    def transform(self, items: List[Dict]) -> sparse.csr_matrix:
        """
        Transform items to TF-IDF vectors.
        
        Args:
            items: List of feature dictionaries
        
        Returns:
            Sparse CSR matrix (n_samples, n_features)
        """
        if not self.fitted:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        print(f"Transforming {len(items)} items to TF-IDF vectors...")
        texts = [self._build_text(item) for item in tqdm(items, desc="Building texts")]
        
        X = self.vectorizer.transform(texts)
        
        print(f"✓ Transformation complete:")
        print(f"  Matrix shape: {X.shape}")
        print(f"  Sparsity: {100 * (1 - X.nnz / (X.shape[0] * X.shape[1])):.2f}%")
        print(f"  Memory: {X.data.nbytes / 1024 / 1024:.2f} MB")
        
        return X
    
    def save(self, path: str):
        """
        Save fitted vectorizer to disk.
        
        Args:
            path: Path to save pickled vectorizer
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        print(f"✓ Vectorizer saved to {path}")
    
    @classmethod
    def load(cls, path: str) -> 'TFIDFVectorizer':
        """
        Load fitted vectorizer from disk.
        
        Args:
            path: Path to pickled vectorizer
        
        Returns:
            Loaded TFIDFVectorizer instance
        """
        with open(path, 'rb') as f:
            vectorizer_obj = pickle.load(f)
        
        instance = cls()
        instance.vectorizer = vectorizer_obj
        instance.fitted = True
        
        print(f"✓ Vectorizer loaded from {path}")
        print(f"  Vocabulary size: {len(instance.vectorizer.vocabulary_):,}")
        
        return instance
    
    def get_feature_names(self) -> List[str]:
        """Get feature names (character n-grams)."""
        if not self.fitted:
            raise ValueError("Vectorizer not fitted")
        return self.vectorizer.get_feature_names_out().tolist()
    
    def get_top_features(self, n: int = 20) -> List[str]:
        """
        Get top n features by document frequency.
        
        Args:
            n: Number of top features to return
        
        Returns:
            List of top n-grams
        """
        if not self.fitted:
            raise ValueError("Vectorizer not fitted")
        
        # Get document frequencies
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Compute document frequency from IDF
        # IDF = log((n_samples + 1) / (df + 1)) + 1
        # So: df = (n_samples + 1) / exp(idf - 1) - 1
        idf = self.vectorizer.idf_
        n_samples = len(idf)
        df = (n_samples + 1) / np.exp(idf - 1) - 1
        
        # Top features by DF
        top_indices = np.argsort(df)[-n:][::-1]
        
        return [(feature_names[i], int(df[i])) for i in top_indices]


def load_features_by_partition(features_path: str) -> Dict[str, List[Dict]]:
    """
    Load features and partition by train/val/test.
    
    Args:
        features_path: Path to features.jsonl.gz
    
    Returns:
        Dictionary with keys 'train', 'val', 'test' mapping to feature lists
    """
    print(f"Loading features from {features_path}...")
    
    partitions = {'train': [], 'val': [], 'test': []}
    
    with gzip.open(features_path, 'rt', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            partition = item.get('particao')
            if partition in partitions:
                partitions[partition].append(item)
    
    for partition, items in partitions.items():
        print(f"  {partition}: {len(items):,} items")
    
    return partitions


def vectorize_and_save(features_path: str, output_dir: str,
                      max_features: int = 10000,
                      ngram_range: Tuple[int, int] = (3, 5)) -> Dict:
    """
    Complete TF-IDF vectorization pipeline: fit on train, transform all partitions, save.
    
    Args:
        features_path: Path to features.jsonl.gz
        output_dir: Directory to save vectorizer and matrices
        max_features: TF-IDF max features
        ngram_range: Character n-gram range
    
    Returns:
        Statistics dictionary
    """
    # Load features
    partitions = load_features_by_partition(features_path)
    
    # Initialize vectorizer
    vectorizer = TFIDFVectorizer(max_features=max_features, ngram_range=ngram_range)
    
    # Fit on training data only
    print(f"\n{'='*60}")
    print("FITTING TF-IDF (training set only)")
    print(f"{'='*60}")
    vectorizer.fit(partitions['train'])
    
    # Transform all partitions
    print(f"\n{'='*60}")
    print("TRANSFORMING PARTITIONS")
    print(f"{'='*60}")
    
    matrices = {}
    stats = {
        'vocabulary_size': len(vectorizer.vectorizer.vocabulary_),
        'ngram_range': ngram_range,
        'max_features': max_features,
        'partition_shapes': {}
    }
    
    for partition_name in ['train', 'val', 'test']:
        print(f"\nTransforming {partition_name} set...")
        X = vectorizer.transform(partitions[partition_name])
        matrices[partition_name] = X
        
        stats['partition_shapes'][partition_name] = X.shape
        stats[f'{partition_name}_sparsity'] = 100 * (1 - X.nnz / (X.shape[0] * X.shape[1]))
    
    # Save vectorizer
    print(f"\n{'='*60}")
    print("SAVING OUTPUTS")
    print(f"{'='*60}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    vectorizer_path = output_path / 'tfidf_vectorizer.pkl'
    vectorizer.save(str(vectorizer_path))
    
    # Save matrices
    for partition_name, X in matrices.items():
        matrix_path = output_path / f'X_tfidf_{partition_name}.npz'
        sparse.save_npz(matrix_path, X)
        print(f"✓ Saved {partition_name} matrix to {matrix_path}")
    
    # Save statistics
    stats_path = output_path / 'tfidf_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"✓ Saved statistics to {stats_path}")
    
    # Save top features for inspection
    top_features = vectorizer.get_top_features(n=100)
    top_features_path = output_path / 'tfidf_top_features.txt'
    with open(top_features_path, 'w', encoding='utf-8') as f:
        f.write("Top 100 character n-grams by document frequency:\n")
        f.write("="*60 + "\n")
        for i, (ngram, df) in enumerate(top_features, 1):
            f.write(f"{i:3d}. {ngram:<30} (df={df})\n")
    print(f"✓ Saved top features to {top_features_path}")
    
    return stats


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='TF-IDF vectorization pipeline')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz',
                       help='Path to features file')
    parser.add_argument('--output-dir', default='data/processed',
                       help='Output directory for vectorizer and matrices')
    parser.add_argument('--max-features', type=int, default=10000,
                       help='Maximum vocabulary size (default: 10000)')
    parser.add_argument('--ngram-min', type=int, default=3,
                       help='Minimum n-gram size (default: 3)')
    parser.add_argument('--ngram-max', type=int, default=5,
                       help='Maximum n-gram size (default: 5)')
    args = parser.parse_args()
    
    if not Path(args.features).exists():
        print(f"❌ Features file not found: {args.features}")
        print("   Run feature engineering first:")
        print("   python scripts/run_feature_engineering.py")
        sys.exit(1)
    
    print(f"{'='*60}")
    print("TF-IDF VECTORIZATION PIPELINE")
    print(f"{'='*60}")
    print(f"Features:     {args.features}")
    print(f"Output dir:   {args.output_dir}")
    print(f"Max features: {args.max_features}")
    print(f"N-gram range: ({args.ngram_min}, {args.ngram_max})")
    print()
    
    stats = vectorize_and_save(
        features_path=args.features,
        output_dir=args.output_dir,
        max_features=args.max_features,
        ngram_range=(args.ngram_min, args.ngram_max)
    )
    
    print(f"\n{'='*60}")
    print("TF-IDF VECTORIZATION COMPLETE")
    print(f"{'='*60}")
    print(f"Vocabulary size: {stats['vocabulary_size']:,}")
    print(f"\nMatrix shapes:")
    for partition, shape in stats['partition_shapes'].items():
        sparsity = stats[f'{partition}_sparsity']
        print(f"  {partition:5s}: {shape[0]:>6,} × {shape[1]:>6,} (sparsity: {sparsity:.2f}%)")
    
    print(f"\nOutput files:")
    output_path = Path(args.output_dir)
    print(f"  Vectorizer:  {output_path / 'tfidf_vectorizer.pkl'}")
    print(f"  Train matrix: {output_path / 'X_tfidf_train.npz'}")
    print(f"  Val matrix:   {output_path / 'X_tfidf_val.npz'}")
    print(f"  Test matrix:  {output_path / 'X_tfidf_test.npz'}")
    print(f"  Statistics:   {output_path / 'tfidf_stats.json'}")
    print(f"{'='*60}")
