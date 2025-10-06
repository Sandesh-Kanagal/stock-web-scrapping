import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MiniBatchKMeans
from textblob import TextBlob
import re
from typing import Dict, List, Tuple, Optional
from utils.logger import setup_logger

class SignalGenerator:
    def __init__(self, config):
        self.config = config
        self.logger = setup_logger("signal_generator")
        self.tfidf = None
        self.svd = None
        self.scaler = StandardScaler()
        self.market_keywords = self._load_market_keywords()
        
    def _load_market_keywords(self) -> Dict[str, List[str]]:
        return {
            'bullish': [
                'buy', 'long', 'bullish', 'target', 'breakout', 'rally', 'surge',
                'pump', 'moon', 'rocket', 'green', 'profit', 'gain', 'rise'
            ],
            'bearish': [
                'sell', 'short', 'bearish', 'fall', 'crash', 'dump', 'decline',
                'red', 'loss', 'drop', 'correction', 'support', 'breakdown'
            ],
            'volume': [
                'volume', 'spike', 'surge', 'heavy', 'institutional', 'fii', 'dii'
            ],
            'technical': [
                'resistance', 'support', 'fibonacci', 'macd', 'rsi', 'ema', 'sma',
                'bollinger', 'stochastic', 'pattern', 'triangle', 'flag'
            ]
        }
    
    def _extract_numerical_features(self, df: pd.DataFrame) -> np.ndarray:
        features = []
        
        for _, row in df.iterrows():
            content = str(row['content']).lower()
            
            numbers = re.findall(r'\d+(?:\.\d+)?', content)
            price_numbers = [float(n) for n in numbers if 50 <= float(n) <= 50000]
            
            feature_vector = [
                row.get('likes', 0),
                row.get('retweets', 0),
                row.get('replies', 0),
                row.get('content_length', 0),
                row.get('word_count', 0),
                len(row.get('hashtags', [])),
                len(row.get('mentions', [])),
                row.get('sentiment_score', 0),
                row.get('bullish_signals', 0),
                row.get('bearish_signals', 0),
                len(price_numbers),
                max(price_numbers) if price_numbers else 0,
                min(price_numbers) if price_numbers else 0,
                np.mean(price_numbers) if price_numbers else 0
            ]
            
            features.append(feature_vector)
        
        return np.array(features)
    
    def _extract_text_features(self, texts: List[str]) -> np.ndarray:
        if self.tfidf is None:
            self.tfidf = TfidfVectorizer(
                max_features=self.config.max_features,
                ngram_range=self.config.ngram_range,
                min_df=self.config.min_df,
                max_df=self.config.max_df,
                stop_words='english'
            )
            
            tfidf_matrix = self.tfidf.fit_transform(texts)
        else:
            tfidf_matrix = self.tfidf.transform(texts)
        
        if self.svd is None:
            self.svd = TruncatedSVD(n_components=self.config.embedding_dim)
            embeddings = self.svd.fit_transform(tfidf_matrix)
        else:
            embeddings = self.svd.transform(tfidf_matrix)
        
        return embeddings
    
    def _calculate_keyword_scores(self, texts: List[str]) -> np.ndarray:
        scores = []
        
        for text in texts:
            text_lower = text.lower()
            text_words = set(text_lower.split())
            
            keyword_scores = []
            for category, keywords in self.market_keywords.items():
                score = sum(1 for keyword in keywords if keyword in text_lower)
                keyword_scores.append(score / len(keywords))
            
            scores.append(keyword_scores)
        
        return np.array(scores)
    
    def _calculate_sentiment_features(self, texts: List[str]) -> np.ndarray:
        sentiment_features = []
        
        for text in texts:
            try:
                blob = TextBlob(text)
                polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity
                
                exclamation_count = text.count('!')
                question_count = text.count('?')
                caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
                
                sentiment_features.append([
                    polarity,
                    subjectivity,
                    exclamation_count,
                    question_count,
                    caps_ratio
                ])
            except:
                sentiment_features.append([0, 0, 0, 0, 0])
        
        return np.array(sentiment_features)
    
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        self.logger.info(f"Generating signals for {len(df)} tweets")
        
        texts = df['content'].fillna('').astype(str).tolist()
        
        numerical_features = self._extract_numerical_features(df)
        text_features = self._extract_text_features(texts)
        keyword_features = self._calculate_keyword_scores(texts)
        sentiment_features = self._calculate_sentiment_features(texts)
        
        all_features = np.hstack([
            numerical_features,
            text_features,
            keyword_features,
            sentiment_features
        ])
        
        scaled_features = self.scaler.fit_transform(all_features)
        
        signals_df = df.copy()
        
        signals_df['bullish_score'] = keyword_features[:, 0]
        signals_df['bearish_score'] = keyword_features[:, 1]
        signals_df['volume_score'] = keyword_features[:, 2]
        signals_df['technical_score'] = keyword_features[:, 3]
        
        signals_df['sentiment_polarity'] = sentiment_features[:, 0]
        signals_df['sentiment_subjectivity'] = sentiment_features[:, 1]
        
        composite_signal = (
            0.3 * keyword_features[:, 0] +  # bullish
            -0.3 * keyword_features[:, 1] +  # bearish (negative)
            0.2 * keyword_features[:, 2] +   # volume
            0.1 * keyword_features[:, 3] +   # technical
            0.1 * sentiment_features[:, 0]   # sentiment polarity
        )
        
        signals_df['composite_signal'] = composite_signal
        signals_df['signal_strength'] = np.abs(composite_signal)
        
        confidence = np.minimum(
            signals_df['signal_strength'] * 2,
            np.ones(len(signals_df))
        )
        signals_df['confidence'] = confidence
        
        signals_df['trading_signal'] = np.where(
            (signals_df['composite_signal'] > 0.1) & (signals_df['confidence'] > self.config.confidence_threshold),
            'BUY',
            np.where(
                (signals_df['composite_signal'] < -0.1) & (signals_df['confidence'] > self.config.confidence_threshold),
                'SELL',
                'HOLD'
            )
        )
        
        kmeans = MiniBatchKMeans(n_clusters=5, random_state=42)
        signals_df['cluster'] = kmeans.fit_predict(scaled_features)
        
        self.logger.info(f"Generated signals - BUY: {(signals_df['trading_signal'] == 'BUY').sum()}, "
                        f"SELL: {(signals_df['trading_signal'] == 'SELL').sum()}, "
                        f"HOLD: {(signals_df['trading_signal'] == 'HOLD').sum()}")
        
        return signals_df
    
    def aggregate_signals(self, signals_df: pd.DataFrame, time_window: str = '1H') -> pd.DataFrame:
        signals_df['timestamp'] = pd.to_datetime(signals_df['timestamp'])
        signals_df.set_index('timestamp', inplace=True)
        
        signals_df['hashtag_str'] = signals_df['hashtags'].apply(
            lambda x: ','.join(x) if isinstance(x, list) else str(x)
        )
        
        agg_functions = {
            'composite_signal': ['mean', 'std', 'count'],
            'confidence': 'mean',
            'bullish_score': 'sum',
            'bearish_score': 'sum',
            'volume_score': 'sum',
            'likes': 'sum',
            'retweets': 'sum'
        }
        
        aggregated = signals_df.groupby([
            pd.Grouper(freq=time_window),
            'hashtag_str'
        ]).agg(agg_functions).reset_index()
        
        aggregated.columns = ['_'.join(col).strip() if col[1] else col[0] for col in aggregated.columns]
        
        aggregated['signal_consensus'] = np.where(
            aggregated['composite_signal_mean'] > 0.05,
            'BULLISH',
            np.where(
                aggregated['composite_signal_mean'] < -0.05,
                'BEARISH',
                'NEUTRAL'
            )
        )
        
        return aggregated
