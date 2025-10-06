import asyncio
import concurrent.futures
from datetime import datetime
import os
from config import CONFIG, STORAGE_CONFIG, ANALYSIS_CONFIG
from scraper.twitter_scraper import TwitterScraper
from data_processing.cleaner import DataCleaner
from storage.parquet_manager import ParquetManager
from analysis.signal_generator import SignalGenerator
from visualization.plotter import MemoryEfficientPlotter
from utils.logger import setup_logger

class TwitterAnalysisPipeline:
    def __init__(self):
        self.logger = setup_logger("main_pipeline")
        self.scraper = TwitterScraper(CONFIG)
        self.cleaner = DataCleaner()
        self.storage = ParquetManager(STORAGE_CONFIG, CONFIG)
        self.signal_generator = SignalGenerator(ANALYSIS_CONFIG)
        self.plotter = MemoryEfficientPlotter()
        
    def run_scraping(self):
        self.logger.info("Starting Twitter scraping process")
        tweets = []
        
        for tweet in self.scraper.scrape_tweets():
            tweets.append(tweet)
            
            if len(tweets) >= CONFIG.batch_size:
                cleaned_tweets = self.cleaner.clean_batch(tweets)
                if cleaned_tweets:
                    filename = f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
                    self.storage.save_batch(cleaned_tweets, filename)
                tweets = []
        
        if tweets:
            cleaned_tweets = self.cleaner.clean_batch(tweets)
            if cleaned_tweets:
                filename = f"final_batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.parquet"
                self.storage.save_batch(cleaned_tweets, filename)
        
        self.logger.info("Scraping process completed")
    
    def process_and_analyze(self):
        self.logger.info("Starting data processing and analysis")
        
        parquet_files = [f for f in os.listdir(CONFIG.output_dir) if f.endswith('.parquet')]
        
        if not parquet_files:
            self.logger.error("No parquet files found for analysis")
            return
        
        merged_file = self.storage.merge_files(
            [os.path.join(CONFIG.output_dir, f) for f in parquet_files],
            "merged_tweets.parquet"
        )
        
        df = self.storage.load_data(merged_file)
        
        if df.empty:
            self.logger.error("No data loaded for analysis")
            return
        
        signals_df = self.signal_generator.generate_signals(df)
        
        signals_file = os.path.join(CONFIG.output_dir, "signals_analysis.parquet")
        signals_df.to_parquet(signals_file, compression='snappy')
        
        aggregated_signals = self.signal_generator.aggregate_signals(signals_df.copy())
        agg_file = os.path.join(CONFIG.output_dir, "aggregated_signals.parquet")
        aggregated_signals.to_parquet(agg_file, compression='snappy')
        
        dashboard_dir = os.path.join(CONFIG.output_dir, "dashboard")
        self.plotter.create_dashboard(signals_df, dashboard_dir)
        
        stats = self.storage.get_stats(merged_file)
        self.logger.info(f"Analysis completed. Stats: {stats}")
        
        return {
            'merged_file': merged_file,
            'signals_file': signals_file,
            'aggregated_file': agg_file,
            'dashboard_dir': dashboard_dir,
            'stats': stats
        }
    
    def run_full_pipeline(self):
        self.logger.info("Starting full Twitter analysis pipeline")
        
        try:
            self.run_scraping()
            results = self.process_and_analyze()
            
            self.logger.info("Pipeline completed successfully")
            return results
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            raise

def main():
    pipeline = TwitterAnalysisPipeline()
    results = pipeline.run_full_pipeline()
    
    if results:
        print(f"\nPipeline Results:")
        print(f"Merged data: {results['merged_file']}")
        print(f"Signals analysis: {results['signals_file']}")
        print(f"Aggregated signals: {results['aggregated_file']}")
        print(f"Dashboard: {results['dashboard_dir']}")
        print(f"\nData Statistics:")
        for key, value in results['stats'].items():
            print(f"  {key}: {value}")

if __name__ == "__main__":
    main()
