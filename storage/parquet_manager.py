import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import os
import hashlib
from typing import List, Dict, Optional, Set
from datetime import datetime
from utils.logger import setup_logger

class ParquetManager:
    def __init__(self, storage_config, scraping_config):
        self.storage_config = storage_config
        self.scraping_config = scraping_config
        self.logger = setup_logger("parquet_manager")
        self.schema = self._create_schema()
        self.seen_hashes: Set[str] = set()
        
    def _create_schema(self) -> pa.Schema:
        return pa.schema([
            pa.field('username', pa.string()),
            pa.field('content', pa.string()),
            pa.field('timestamp', pa.timestamp('us')),
            pa.field('hashtags', pa.list_(pa.string())),
            pa.field('mentions', pa.list_(pa.string())),
            pa.field('likes', pa.int64()),
            pa.field('retweets', pa.int64()),
            pa.field('replies', pa.int64()),
            pa.field('sentiment_score', pa.float64()),
            pa.field('bullish_signals', pa.int64()),
            pa.field('bearish_signals', pa.int64()),
            pa.field('price_targets', pa.list_(pa.float64())),
            pa.field('has_market_terms', pa.bool_()),
            pa.field('content_length', pa.int64()),
            pa.field('word_count', pa.int64()),
            pa.field('scraped_at', pa.timestamp('us')),
            pa.field('tweet_hash', pa.string())
        ])
    
    def _generate_hash(self, tweet: Dict) -> str:
        hash_string = f"{tweet['username']}_{tweet['timestamp']}_{tweet['content']}"
        return hashlib.md5(hash_string.encode()).hexdigest()
    
    def _prepare_dataframe(self, tweets: List[Dict]) -> pd.DataFrame:
        processed_tweets = []
        
        for tweet in tweets:
            tweet_hash = self._generate_hash(tweet)
            
            if tweet_hash in self.seen_hashes:
                continue
            
            self.seen_hashes.add(tweet_hash)
            
            processed_tweet = {
                'username': tweet.get('username', ''),
                'content': tweet.get('content', ''),
                'timestamp': pd.to_datetime(tweet.get('timestamp')),
                'hashtags': tweet.get('hashtags', []),
                'mentions': tweet.get('mentions', []),
                'likes': tweet.get('likes', 0),
                'retweets': tweet.get('retweets', 0),
                'replies': tweet.get('replies', 0),
                'sentiment_score': tweet.get('sentiment_score', 0.0),
                'bullish_signals': tweet.get('bullish_signals', 0),
                'bearish_signals': tweet.get('bearish_signals', 0),
                'price_targets': tweet.get('price_targets', []),
                'has_market_terms': tweet.get('has_market_terms', False),
                'content_length': tweet.get('content_length', 0),
                'word_count': tweet.get('word_count', 0),
                'scraped_at': pd.to_datetime(tweet.get('scraped_at')),
                'tweet_hash': tweet_hash
            }
            
            processed_tweets.append(processed_tweet)
        
        return pd.DataFrame(processed_tweets)
    
    def save_batch(self, tweets: List[Dict], filename: Optional[str] = None) -> str:
        if not tweets:
            self.logger.warning("No tweets to save")
            return ""
        
        df = self._prepare_dataframe(tweets)
        
        if df.empty:
            self.logger.warning("All tweets were duplicates")
            return ""
        
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"tweets_{timestamp}.parquet"
        
        filepath = os.path.join(self.scraping_config.output_dir, filename)
        
        table = pa.Table.from_pandas(df, schema=self.schema)
        
        pq.write_table(
            table, 
            filepath,
            compression=self.storage_config.parquet_compression,
            use_dictionary=True,
            row_group_size=self.storage_config.chunk_size
        )
        
        self.logger.info(f"Saved {len(df)} tweets to {filepath}")
        return filepath
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        try:
            df = pd.read_parquet(filepath)
            
            existing_hashes = set(df['tweet_hash'].tolist())
            self.seen_hashes.update(existing_hashes)
            
            self.logger.info(f"Loaded {len(df)} tweets from {filepath}")
            return df
        except Exception as e:
            self.logger.error(f"Error loading {filepath}: {e}")
            return pd.DataFrame()
    
    def merge_files(self, input_files: List[str], output_file: str) -> str:
        all_dfs = []
        
        for file in input_files:
            df = self.load_data(file)
            if not df.empty:
                all_dfs.append(df)
        
        if not all_dfs:
            self.logger.warning("No data to merge")
            return ""
        
        merged_df = pd.concat(all_dfs, ignore_index=True)
        merged_df = merged_df.drop_duplicates(subset=['tweet_hash'])
        
        output_path = os.path.join(self.scraping_config.output_dir, output_file)
        
        table = pa.Table.from_pandas(merged_df, schema=self.schema)
        pq.write_table(
            table,
            output_path,
            compression=self.storage_config.parquet_compression,
            use_dictionary=True
        )
        
        self.logger.info(f"Merged {len(merged_df)} unique tweets to {output_path}")
        return output_path
    
    def get_stats(self, filepath: str) -> Dict:
        df = pd.read_parquet(filepath)
        
        return {
            'total_tweets': len(df),
            'unique_users': df['username'].nunique(),
            'date_range': {
                'start': df['timestamp'].min().isoformat(),
                'end': df['timestamp'].max().isoformat()
            },
            'sentiment_distribution': {
                'positive': (df['sentiment_score'] > 0).sum(),
                'negative': (df['sentiment_score'] < 0).sum(),
                'neutral': (df['sentiment_score'] == 0).sum()
            },
            'engagement_stats': {
                'avg_likes': df['likes'].mean(),
                'avg_retweets': df['retweets'].mean(),
                'total_engagement': (df['likes'] + df['retweets'] + df['replies']).sum()
            },
            'file_size_mb': os.path.getsize(filepath) / (1024 * 1024)
        }
