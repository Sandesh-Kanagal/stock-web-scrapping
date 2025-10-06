import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.dates as mdates
from wordcloud import WordCloud
import io
import base64
from utils.logger import setup_logger

class MemoryEfficientPlotter:
    def __init__(self):
        self.logger = setup_logger("plotter")
        plt.style.use('seaborn-v0_8')
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
    def _sample_data(self, df: pd.DataFrame, max_points: int = 1000) -> pd.DataFrame:
        if len(df) <= max_points:
            return df
        
        return df.sample(n=max_points, random_state=42)
    
    def plot_sentiment_timeline(self, df: pd.DataFrame, output_path: str, sample_size: int = 1000):
        sampled_df = self._sample_data(df, sample_size)
        sampled_df['timestamp'] = pd.to_datetime(sampled_df['timestamp'])
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        
        hourly_sentiment = sampled_df.set_index('timestamp').resample('1H')['composite_signal'].mean()
        
        ax1.plot(hourly_sentiment.index, hourly_sentiment.values, linewidth=2, color=self.colors[0])
        ax1.axhline(y=0, color='black', linestyle='--', alpha=0.5)
        ax1.set_title('Market Sentiment Over Time')
        ax1.set_ylabel('Composite Signal')
        ax1.grid(True, alpha=0.3)
        
        signal_counts = sampled_df['trading_signal'].value_counts()
        ax2.pie(signal_counts.values, labels=signal_counts.index, autopct='%1.1f%%', 
                colors=self.colors[:len(signal_counts)])
        ax2.set_title('Trading Signal Distribution')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Sentiment timeline saved to {output_path}")
    
    def plot_engagement_analysis(self, df: pd.DataFrame, output_path: str, sample_size: int = 1000):
        sampled_df = self._sample_data(df, sample_size)
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        ax1.scatter(sampled_df['likes'], sampled_df['composite_signal'], 
                   alpha=0.6, s=30, color=self.colors[0])
        ax1.set_xlabel('Likes')
        ax1.set_ylabel('Composite Signal')
        ax1.set_title('Likes vs Signal Strength')
        
        ax2.scatter(sampled_df['retweets'], sampled_df['composite_signal'], 
                   alpha=0.6, s=30, color=self.colors[1])
        ax2.set_xlabel('Retweets')
        ax2.set_ylabel('Composite Signal')
        ax2.set_title('Retweets vs Signal Strength')
        
        top_users = sampled_df.groupby('username')['composite_signal'].mean().nlargest(10)
        ax3.barh(range(len(top_users)), top_users.values, color=self.colors[2])
        ax3.set_yticks(range(len(top_users)))
        ax3.set_yticklabels([name[:15] + '...' if len(name) > 15 else name for name in top_users.index])
        ax3.set_xlabel('Average Signal')
        ax3.set_title('Top 10 Users by Signal Strength')
        
        hashtag_signals = sampled_df.explode('hashtags').groupby('hashtags')['composite_signal'].mean().nlargest(8)
        ax4.bar(range(len(hashtag_signals)), hashtag_signals.values, color=self.colors[3])
        ax4.set_xticks(range(len(hashtag_signals)))
        ax4.set_xticklabels(hashtag_signals.index, rotation=45)
        ax4.set_ylabel('Average Signal')
        ax4.set_title('Hashtag Signal Strength')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Engagement analysis saved to {output_path}")
    
    def plot_signal_distribution(self, df: pd.DataFrame, output_path: str):
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        ax1.hist(df['composite_signal'], bins=50, alpha=0.7, color=self.colors[0], edgecolor='black')
        ax1.axvline(df['composite_signal'].mean(), color='red', linestyle='--', 
                   label=f'Mean: {df["composite_signal"].mean():.3f}')
        ax1.set_xlabel('Composite Signal')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Signal Distribution')
        ax1.legend()
        
        ax2.hist(df['confidence'], bins=30, alpha=0.7, color=self.colors[1], edgecolor='black')
        ax2.axvline(df['confidence'].mean(), color='red', linestyle='--',
                   label=f'Mean: {df["confidence"].mean():.3f}')
        ax2.set_xlabel('Confidence')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Confidence Distribution')
        ax2.legend()
        
        signal_by_hour = df.copy()
        signal_by_hour['hour'] = pd.to_datetime(signal_by_hour['timestamp']).dt.hour
        hourly_signals = signal_by_hour.groupby('hour')['composite_signal'].mean()
        
        ax3.plot(hourly_signals.index, hourly_signals.values, marker='o', linewidth=2, color=self.colors[2])
        ax3.set_xlabel('Hour of Day')
        ax3.set_ylabel('Average Signal')
        ax3.set_title('Signal Strength by Hour')
        ax3.grid(True, alpha=0.3)
        
        cluster_signals = df.groupby('cluster')['composite_signal'].mean()
        ax4.bar(cluster_signals.index, cluster_signals.values, color=self.colors[4])
        ax4.set_xlabel('Cluster')
        ax4.set_ylabel('Average Signal')
        ax4.set_title('Signal by Cluster')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Signal distribution saved to {output_path}")
    
    def create_wordcloud(self, texts: List[str], output_path: str, max_words: int = 100):
        combined_text = ' '.join(texts[:1000])  # Limit to first 1000 texts for memory efficiency
        
        wordcloud = WordCloud(
            width=800, 
            height=400, 
            background_color='white',
            max_words=max_words,
            colormap='viridis'
        ).generate(combined_text)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Most Common Words in Tweets')
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Word cloud saved to {output_path}")
    
    def plot_correlation_matrix(self, df: pd.DataFrame, output_path: str):
        numeric_cols = [
            'likes', 'retweets', 'replies', 'sentiment_score', 
            'bullish_signals', 'bearish_signals', 'composite_signal', 
            'confidence', 'content_length', 'word_count'
        ]
        
        available_cols = [col for col in numeric_cols if col in df.columns]
        corr_matrix = df[available_cols].corr()
        
        plt.figure(figsize=(10, 8))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                    square=True, linewidths=0.5, cbar_kws={"shrink": .8})
        plt.title('Feature Correlation Matrix')
        plt.tight_layout()
        plt.savefig(output_path, dpi=100, bbox_inches='tight')
        plt.close()
        
        self.logger.info(f"Correlation matrix saved to {output_path}")
    
    def create_dashboard(self, df: pd.DataFrame, output_dir: str):
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        self.plot_sentiment_timeline(df, f"{output_dir}/sentiment_timeline.png")
        self.plot_engagement_analysis(df, f"{output_dir}/engagement_analysis.png")
        self.plot_signal_distribution(df, f"{output_dir}/signal_distribution.png")
        self.plot_correlation_matrix(df, f"{output_dir}/correlation_matrix.png")
        
        if 'content' in df.columns:
            self.create_wordcloud(df['content'].tolist(), f"{output_dir}/wordcloud.png")
        
        self.logger.info(f"Dashboard created in {output_dir}")
        
        return {
            'sentiment_timeline': f"{output_dir}/sentiment_timeline.png",
            'engagement_analysis': f"{output_dir}/engagement_analysis.png",
            'signal_distribution': f"{output_dir}/signal_distribution.png",
            'correlation_matrix': f"{output_dir}/correlation_matrix.png",
            'wordcloud': f"{output_dir}/wordcloud.png"
        }
