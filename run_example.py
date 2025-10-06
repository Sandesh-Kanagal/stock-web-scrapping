from main import TwitterAnalysisPipeline
import pandas as pd
import os

def run_demo():
    print("Twitter Stock Market Analysis - Demo Run")
    print("=" * 50)
    
    pipeline = TwitterAnalysisPipeline()
    
    print("Running full pipeline...")
    results = pipeline.run_full_pipeline()
    
    if results:
        print(f"\n✅ Pipeline completed successfully!")
        print(f"📊 Data files created:")
        print(f"   - Merged tweets: {results['merged_file']}")
        print(f"   - Trading signals: {results['signals_file']}")
        print(f"   - Aggregated signals: {results['aggregated_file']}")
        print(f"   - Dashboard: {results['dashboard_dir']}")
        
        print(f"\n📈 Dataset Statistics:")
        stats = results['stats']
        print(f"   - Total tweets: {stats['total_tweets']}")
        print(f"   - Unique users: {stats['unique_users']}")
        print(f"   - Date range: {stats['date_range']['start']} to {stats['date_range']['end']}")
        print(f"   - Sentiment distribution:")
        print(f"     • Positive: {stats['sentiment_distribution']['positive']}")
        print(f"     • Negative: {stats['sentiment_distribution']['negative']}")
        print(f"     • Neutral: {stats['sentiment_distribution']['neutral']}")
        print(f"   - File size: {stats['file_size_mb']:.2f} MB")
        
        if os.path.exists(results['signals_file']):
            signals_df = pd.read_parquet(results['signals_file'])
            buy_signals = (signals_df['trading_signal'] == 'BUY').sum()
            sell_signals = (signals_df['trading_signal'] == 'SELL').sum()
            hold_signals = (signals_df['trading_signal'] == 'HOLD').sum()
            
            print(f"\n🎯 Trading Signals Generated:")
            print(f"   - BUY signals: {buy_signals}")
            print(f"   - SELL signals: {sell_signals}")
            print(f"   - HOLD signals: {hold_signals}")
            
            avg_confidence = signals_df['confidence'].mean()
            print(f"   - Average confidence: {avg_confidence:.3f}")
        
        print(f"\n📁 Output files location: {os.path.abspath('data')}")
        print(f"🖼️  Visualizations location: {os.path.abspath(results['dashboard_dir'])}")
        
    else:
        print("❌ Pipeline failed to complete")

if __name__ == "__main__":
    run_demo()
