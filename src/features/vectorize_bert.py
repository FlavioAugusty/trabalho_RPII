"""
BERTimbau embedding pipeline for procurement item descriptions.

Implements semantic dense representation using pre-trained transformer (Section 4.3 of paper).
This captures semantic similarity beyond literal matches, handling synonyms and paraphrases.

Model: neuralmind/bert-base-portuguese-cased (BERTimbau)
- Pre-trained on Brazilian Portuguese corpora
- 768-dimensional embeddings
- Max sequence length: 512 tokens

Configuration:
- Batch processing (batch_size=32) for efficiency
- Mean pooling of token embeddings for sentence representation
- Same concatenated text as TF-IDF: tokens_limpos + substantivo_canonico + especificacao_tecnica

Output: Dense numpy arrays saved as .npy files
"""

import json
import gzip
import pickle
from pathlib import Path
from typing import List, Dict
import numpy as np
from tqdm import tqdm
import torch
from sentence_transformers import SentenceTransformer


class BERTEmbedder:
    """
    BERTimbau embedding for procurement text.
    """
    
    def __init__(self, model_name: str = 'neuralmind/bert-base-portuguese-cased',
                 batch_size: int = 32, max_length: int = 512):
        """
        Initialize BERT embedder.
        
        Args:
            model_name: HuggingFace model identifier
            batch_size: Batch size for encoding
            max_length: Maximum sequence length (truncate if longer)
        """
        print(f"Loading BERT model: {model_name}...")
        
        # Use sentence-transformers for efficient encoding
        # It handles mean pooling automatically
        self.model = SentenceTransformer(model_name)
        
        # Set max length
        self.model.max_seq_length = max_length
        
        self.batch_size = batch_size
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        
        # Check if GPU available
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)
        
        print(f"✓ Model loaded:")
        print(f"  Device: {self.device}")
        print(f"  Embedding dimension: {self.embedding_dim}")
        print(f"  Max sequence length: {max_length}")
        print(f"  Batch size: {batch_size}")
    
    def _build_text(self, item: Dict) -> str:
        """
        Build concatenated text from item features.
        
        Same concatenation as TF-IDF for fair comparison.
        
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
            for value in specs.values():
                if value:
                    parts.append(str(value))
        
        return ' '.join(parts)
    
    def encode(self, items: List[Dict], show_progress: bool = True) -> np.ndarray:
        """
        Encode items to BERT embeddings.
        
        Args:
            items: List of feature dictionaries
            show_progress: Whether to show progress bar
        
        Returns:
            Dense numpy array (n_samples, embedding_dim)
        """
        print(f"Encoding {len(items)} items to BERTimbau embeddings...")
        
        # Build texts
        texts = [self._build_text(item) for item in tqdm(items, desc="Building texts", disable=not show_progress)]
        
        # Encode in batches
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=False  # Keep raw embeddings
        )
        
        print(f"✓ Encoding complete:")
        print(f"  Matrix shape: {embeddings.shape}")
        print(f"  Memory: {embeddings.nbytes / 1024 / 1024:.2f} MB")
        print(f"  Dtype: {embeddings.dtype}")
        
        return embeddings
    
    def save_embeddings(self, embeddings: np.ndarray, path: str):
        """
        Save embeddings to disk.
        
        Args:
            embeddings: Numpy array of embeddings
            path: Path to save .npy file
        """
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.save(path, embeddings)
        print(f"✓ Embeddings saved to {path}")
    
    @staticmethod
    def load_embeddings(path: str) -> np.ndarray:
        """
        Load embeddings from disk.
        
        Args:
            path: Path to .npy file
        
        Returns:
            Numpy array of embeddings
        """
        embeddings = np.load(path)
        print(f"✓ Embeddings loaded from {path}")
        print(f"  Shape: {embeddings.shape}")
        return embeddings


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


def embed_and_save(features_path: str, output_dir: str,
                  model_name: str = 'neuralmind/bert-base-portuguese-cased',
                  batch_size: int = 32) -> Dict:
    """
    Complete BERT embedding pipeline: encode all partitions, save.
    
    Args:
        features_path: Path to features.jsonl.gz
        output_dir: Directory to save embeddings
        model_name: HuggingFace model identifier
        batch_size: Batch size for encoding
    
    Returns:
        Statistics dictionary
    """
    import time
    
    # Load features
    partitions = load_features_by_partition(features_path)
    
    # Initialize embedder
    embedder = BERTEmbedder(model_name=model_name, batch_size=batch_size)
    
    # Encode all partitions
    print(f"\n{'='*60}")
    print("ENCODING PARTITIONS")
    print(f"{'='*60}")
    
    embeddings = {}
    stats = {
        'model_name': model_name,
        'embedding_dim': embedder.embedding_dim,
        'batch_size': batch_size,
        'device': embedder.device,
        'partition_shapes': {},
        'encoding_times': {}
    }
    
    for partition_name in ['train', 'val', 'test']:
        print(f"\nEncoding {partition_name} set...")
        start_time = time.time()
        
        X = embedder.encode(partitions[partition_name], show_progress=True)
        embeddings[partition_name] = X
        
        elapsed = time.time() - start_time
        items_per_sec = len(partitions[partition_name]) / elapsed if elapsed > 0 else 0
        
        stats['partition_shapes'][partition_name] = X.shape
        stats['encoding_times'][partition_name] = {
            'total_seconds': elapsed,
            'items_per_second': items_per_sec
        }
        
        print(f"  Time: {elapsed:.1f}s ({items_per_sec:.1f} items/s)")
    
    # Save embeddings
    print(f"\n{'='*60}")
    print("SAVING OUTPUTS")
    print(f"{'='*60}")
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for partition_name, X in embeddings.items():
        embedding_path = output_path / f'X_bert_{partition_name}.npy'
        embedder.save_embeddings(X, str(embedding_path))
    
    # Save statistics
    stats_path = output_path / 'bert_stats.json'
    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)
    print(f"✓ Saved statistics to {stats_path}")
    
    # Compute and save embedding statistics (mean, std per dimension)
    train_embeddings = embeddings['train']
    embedding_stats = {
        'mean': train_embeddings.mean(axis=0).tolist(),
        'std': train_embeddings.std(axis=0).tolist(),
        'min': train_embeddings.min(axis=0).tolist(),
        'max': train_embeddings.max(axis=0).tolist()
    }
    
    embedding_stats_path = output_path / 'bert_embedding_stats.json'
    with open(embedding_stats_path, 'w') as f:
        json.dump(embedding_stats, f, indent=2)
    print(f"✓ Saved embedding statistics to {embedding_stats_path}")
    
    return stats


def compare_similarity_examples(features_path: str, embedder: BERTEmbedder, n_examples: int = 5):
    """
    Compare BERT similarity for example item pairs (for validation).
    
    Args:
        features_path: Path to features file
        embedder: Initialized BERTEmbedder
        n_examples: Number of example pairs to show
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Load small sample
    items = []
    with gzip.open(features_path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 100:  # Just first 100 for demo
                break
            items.append(json.loads(line))
    
    # Encode
    embeddings = embedder.encode(items, show_progress=False)
    
    # Compute pairwise similarities
    similarities = cosine_similarity(embeddings)
    
    print(f"\n{'='*60}")
    print("EXAMPLE SIMILARITY PAIRS")
    print(f"{'='*60}")
    
    # Find most similar pairs (excluding self-similarity)
    np.fill_diagonal(similarities, -1)  # Exclude diagonal
    
    for _ in range(n_examples):
        # Find max similarity
        i, j = np.unravel_index(similarities.argmax(), similarities.shape)
        sim = similarities[i, j]
        
        desc_i = items[i].get('descricao_bruta', '')[:60]
        desc_j = items[j].get('descricao_bruta', '')[:60]
        
        print(f"\nSimilarity: {sim:.4f}")
        print(f"  Item A: {desc_i}")
        print(f"  Item B: {desc_j}")
        
        # Zero out to find next pair
        similarities[i, j] = -1
        similarities[j, i] = -1


if __name__ == '__main__':
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='BERTimbau embedding pipeline')
    parser.add_argument('--features', default='data/processed/features.jsonl.gz',
                       help='Path to features file')
    parser.add_argument('--output-dir', default='data/processed',
                       help='Output directory for embeddings')
    parser.add_argument('--model', default='neuralmind/bert-base-portuguese-cased',
                       help='HuggingFace model identifier (default: BERTimbau)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for encoding (default: 32)')
    parser.add_argument('--show-examples', action='store_true',
                       help='Show example similarity pairs after encoding')
    args = parser.parse_args()
    
    if not Path(args.features).exists():
        print(f"❌ Features file not found: {args.features}")
        print("   Run feature engineering first:")
        print("   python scripts/run_feature_engineering.py")
        sys.exit(1)
    
    print(f"{'='*60}")
    print("BERTIMBAU EMBEDDING PIPELINE")
    print(f"{'='*60}")
    print(f"Features:   {args.features}")
    print(f"Output dir: {args.output_dir}")
    print(f"Model:      {args.model}")
    print(f"Batch size: {args.batch_size}")
    print()
    
    stats = embed_and_save(
        features_path=args.features,
        output_dir=args.output_dir,
        model_name=args.model,
        batch_size=args.batch_size
    )
    
    print(f"\n{'='*60}")
    print("BERTIMBAU EMBEDDING COMPLETE")
    print(f"{'='*60}")
    print(f"Model: {stats['model_name']}")
    print(f"Embedding dimension: {stats['embedding_dim']}")
    print(f"Device: {stats['device']}")
    
    print(f"\nMatrix shapes:")
    for partition, shape in stats['partition_shapes'].items():
        time_info = stats['encoding_times'][partition]
        print(f"  {partition:5s}: {shape[0]:>6,} × {shape[1]:>3,} "
              f"({time_info['total_seconds']:.1f}s, {time_info['items_per_second']:.1f} items/s)")
    
    total_time = sum(t['total_seconds'] for t in stats['encoding_times'].values())
    print(f"\nTotal encoding time: {total_time:.1f}s ({total_time/60:.1f} minutes)")
    
    print(f"\nOutput files:")
    output_path = Path(args.output_dir)
    print(f"  Train embeddings: {output_path / 'X_bert_train.npy'}")
    print(f"  Val embeddings:   {output_path / 'X_bert_val.npy'}")
    print(f"  Test embeddings:  {output_path / 'X_bert_test.npy'}")
    print(f"  Statistics:       {output_path / 'bert_stats.json'}")
    
    # Optional: show similarity examples
    if args.show_examples:
        embedder = BERTEmbedder(model_name=args.model, batch_size=args.batch_size)
        compare_similarity_examples(args.features, embedder, n_examples=5)
    
    print(f"{'='*60}")
