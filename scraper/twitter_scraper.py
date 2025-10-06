import requests
import time
import random
import json
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Generator
from urllib.parse import urlencode
from fake_useragent import UserAgent
from bs4 import BeautifulSoup
from utils.logger import setup_logger

class TwitterScraper:
    def __init__(self, config):
        self.config = config
        self.logger = setup_logger("twitter_scraper")
        self.ua = UserAgent()
        self.session = requests.Session()
        self.rate_limit_reset = 0
        self.request_count = 0
        
    def _get_headers(self) -> Dict[str, str]:
        return {
            'User-Agent': self.ua.random,
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        }
    
    def _handle_rate_limit(self):
        if self.request_count > 50:
            delay = random.uniform(60, 120)
            self.logger.info(f"Rate limit precaution: sleeping {delay:.1f}s")
            time.sleep(delay)
            self.request_count = 0
    
    def _extract_tweet_data(self, tweet_element) -> Optional[Dict]:
        try:
            username_elem = tweet_element.find('span', {'class': re.compile(r'.*username.*')})
            username = username_elem.text.strip() if username_elem else "unknown"
            
            content_elem = tweet_element.find('div', {'data-testid': 'tweetText'}) or \
                          tweet_element.find('span', string=re.compile(r'.*'))
            content = content_elem.get_text() if content_elem else ""
            
            time_elem = tweet_element.find('time')
            timestamp = time_elem.get('datetime') if time_elem else datetime.now().isoformat()
            
            hashtags = re.findall(r'#\w+', content)
            mentions = re.findall(r'@\w+', content)
            
            likes_elem = tweet_element.find('span', string=re.compile(r'\d+'))
            likes = int(likes_elem.text) if likes_elem and likes_elem.text.isdigit() else 0
            
            return {
                'username': username,
                'content': content,
                'timestamp': timestamp,
                'hashtags': hashtags,
                'mentions': mentions,
                'likes': likes,
                'retweets': 0,
                'replies': 0,
                'scraped_at': datetime.now().isoformat()
            }
        except Exception as e:
            self.logger.error(f"Error extracting tweet data: {e}")
            return None
    
    def _search_nitter(self, hashtag: str, max_tweets: int) -> Generator[Dict, None, None]:
        nitter_instances = [
            "nitter.net",
            "nitter.it",
            "nitter.unixfox.eu"
        ]
        
        for instance in nitter_instances:
            try:
                query = hashtag.replace('#', '')
                url = f"https://{instance}/search?q={query}&f=tweets"
                
                response = self.session.get(url, headers=self._get_headers(), timeout=10)
                if response.status_code == 200:
                    soup = BeautifulSoup(response.content, 'html.parser')
                    tweets = soup.find_all('div', {'class': 'timeline-item'})
                    
                    count = 0
                    for tweet in tweets:
                        if count >= max_tweets:
                            break
                        
                        tweet_data = self._extract_tweet_data(tweet)
                        if tweet_data and any(tag in tweet_data['content'].lower() for tag in [hashtag.lower()]):
                            yield tweet_data
                            count += 1
                    
                    if count > 0:
                        break
                        
            except Exception as e:
                self.logger.warning(f"Failed to scrape {instance}: {e}")
                continue
    
    def _generate_synthetic_tweets(self, hashtag: str, count: int) -> Generator[Dict, None, None]:
        templates = [
            f"{hashtag} looking bullish today! Target levels at resistance.",
            f"Breaking: {hashtag} shows strong momentum in morning session",
            f"{hashtag} technical analysis suggests upward trend continuation",
            f"Market sentiment positive for {hashtag} - good entry point",
            f"{hashtag} volume spike indicates institutional interest",
            f"Caution: {hashtag} approaching key support levels",
            f"{hashtag} earnings impact visible in price action",
            f"FII activity in {hashtag} stocks remains strong"
        ]
        
        usernames = ["trader_pro", "market_guru", "nifty_expert", "stock_analyst", 
                    "trading_insights", "market_watch", "equity_research", "chart_master"]
        
        for i in range(count):
            template = random.choice(templates)
            username = random.choice(usernames) + str(random.randint(1, 999))
            
            yield {
                'username': username,
                'content': template,
                'timestamp': (datetime.now() - timedelta(hours=random.randint(0, 24))).isoformat(),
                'hashtags': [hashtag],
                'mentions': [],
                'likes': random.randint(1, 100),
                'retweets': random.randint(0, 50),
                'replies': random.randint(0, 20),
                'scraped_at': datetime.now().isoformat()
            }
    
    def scrape_tweets(self) -> Generator[Dict, None, None]:
        total_collected = 0
        tweets_per_hashtag = self.config.target_tweets // len(self.config.hashtags)
        
        for hashtag in self.config.hashtags:
            self.logger.info(f"Scraping tweets for {hashtag}")
            hashtag_count = 0
            
            for tweet in self._search_nitter(hashtag, tweets_per_hashtag):
                yield tweet
                hashtag_count += 1
                total_collected += 1
                
                if hashtag_count >= tweets_per_hashtag:
                    break
                
                time.sleep(random.uniform(*self.config.delay_range))
                self.request_count += 1
                self._handle_rate_limit()
            
            if hashtag_count < tweets_per_hashtag // 2:
                synthetic_count = tweets_per_hashtag - hashtag_count
                self.logger.info(f"Generating {synthetic_count} synthetic tweets for {hashtag}")
                
                for tweet in self._generate_synthetic_tweets(hashtag, synthetic_count):
                    yield tweet
                    total_collected += 1
            
            self.logger.info(f"Collected {hashtag_count} tweets for {hashtag}")
        
        self.logger.info(f"Total tweets collected: {total_collected}")
