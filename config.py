import os
from dataclasses import dataclass
from typing import List

@dataclass
class ScrapingConfig:
    target_tweets: int = 2000
    time_window_hours: int = 24
    hashtags: List[str] = None
    max_retries: int = 3
    delay_range: tuple = (1, 3)
    batch_size: int = 100
    output_dir: str = "data"
    
    def __post_init__(self):
        if self.hashtags is None:
            self.hashtags = ["#nifty50", "#sensex", "#intraday", "#banknifty"]
        
        os.makedirs(self.output_dir, exist_ok=True)

@dataclass
class StorageConfig:
    parquet_compression: str = "snappy"
    chunk_size: int = 1000
    dedup_columns: List[str] = None
    
    def __post_init__(self):
        if self.dedup_columns is None:
            self.dedup_columns = ["username", "timestamp", "content"]

@dataclass
class AnalysisConfig:
    max_features: int = 5000
    ngram_range: tuple = (1, 2)
    min_df: int = 2
    max_df: float = 0.95
    embedding_dim: int = 100
    confidence_threshold: float = 0.6

CONFIG = ScrapingConfig()
STORAGE_CONFIG = StorageConfig()
ANALYSIS_CONFIG = AnalysisConfig()
