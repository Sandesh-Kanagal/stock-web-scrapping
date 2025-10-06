import re
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime
import unicodedata
from utils.logger import setup_logger

class DataCleaner:
    def __init__(self):
        self.logger = setup_logger("data_cleaner")
        self.indian_stock_terms = {
            'nifty', 'sensex', 'banknifty', 'bse', 'nse', 'intraday', 'swing',
            'breakout', 'support', 'resistance', 'bullish', 'bearish', 'calls',
            'puts', 'futures', 'options', 'fii', 'dii', 'retail', 'institutional'
        }
        
    def normalize_unicode(self, text: str) -> str:
        if not isinstance(text, str):
            return str(text)
        
        text = unicodedata.normalize('NFKD', text)
        text = text.encode('ascii', 'ignore').decode('ascii')
        return text
    
    def clean_content(self, content: str) -> str:
        if not isinstance(content, str):
            return ""
        
        content = self.normalize_unicode(content)
        content = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', content)
        content = re.sub(r'@\w+', '', content)
        content = re.sub(r'RT\s+', '', content)
        content = re.sub(r'\s+', ' ', content)
        content = content.strip()
        
        return content
    
    def extract_market_signals(self, content: str) -> Dict[str, any]:
        content_lower = content.lower()
        
        bullish_words = ['bullish', 'buy', 'long', 'target', 'breakout', 'rally', 'surge', 'pump']
        bearish_words = ['bearish', 'sell', 'short', 'fall', 'crash', 'dump', 'decline']
        
        bullish_score = sum(1 for word in bullish_words if word in content_lower)
        bearish_score = sum(1 for word in bearish_words if word in content_lower)
        
        sentiment_score = (bullish_score - bearish_score) / max(len(content.split()), 1)
        
        numbers = re.findall(r'\d+(?:\.\d+)?', content)
        price_targets = [float(n) for n in numbers if 50 <= float(n) <= 50000]
        
        return {
            'sentiment_score': sentiment_score,
            'bullish_signals': bullish_score,
            'bearish_signals': bearish_score,
            'price_targets': price_targets,
            'has_market_terms': any(term in content_lower for term in self.indian_stock_terms)
        }
    
    def validate_tweet(self, tweet: Dict) -> bool:
        required_fields = ['username', 'content', 'timestamp']
        
        if not all(field in tweet for field in required_fields):
            return False
        
        if not tweet['content'] or len(tweet['content'].strip()) < 10:
            return False
        
        if not tweet['username'] or len(tweet['username'].strip()) < 2:
            return False
        
        try:
            datetime.fromisoformat(tweet['timestamp'].replace('Z', '+00:00'))
        except:
            return False
        
        return True
    
    def clean_tweet(self, tweet: Dict) -> Optional[Dict]:
        if not self.validate_tweet(tweet):
            return None
        
        cleaned_tweet = tweet.copy()
        
        cleaned_tweet['content'] = self.clean_content(tweet['content'])
        cleaned_tweet['username'] = self.normalize_unicode(tweet['username']).strip()
        
        if 'hashtags' in tweet and isinstance(tweet['hashtags'], list):
            cleaned_tweet['hashtags'] = [tag.lower() for tag in tweet['hashtags'] if isinstance(tag, str)]
        else:
            cleaned_tweet['hashtags'] = []
        
        if 'mentions' in tweet and isinstance(tweet['mentions'], list):
            cleaned_tweet['mentions'] = [mention.lower() for mention in tweet['mentions'] if isinstance(mention, str)]
        else:
            cleaned_tweet['mentions'] = []
        
        for metric in ['likes', 'retweets', 'replies']:
            if metric in tweet:
                try:
                    cleaned_tweet[metric] = max(0, int(tweet[metric]))
                except:
                    cleaned_tweet[metric] = 0
            else:
                cleaned_tweet[metric] = 0
        
        market_signals = self.extract_market_signals(cleaned_tweet['content'])
        cleaned_tweet.update(market_signals)
        
        cleaned_tweet['content_length'] = len(cleaned_tweet['content'])
        cleaned_tweet['word_count'] = len(cleaned_tweet['content'].split())
        
        return cleaned_tweet
    
    def clean_batch(self, tweets: List[Dict]) -> List[Dict]:
        cleaned_tweets = []
        
        for tweet in tweets:
            cleaned = self.clean_tweet(tweet)
            if cleaned:
                cleaned_tweets.append(cleaned)
        
        self.logger.info(f"Cleaned {len(cleaned_tweets)}/{len(tweets)} tweets")
        return cleaned_tweets
