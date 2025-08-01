#!/usr/bin/env python3
"""
Example usage of the CryptoDataDownloader
"""

from crypto_data_downloader import CryptoDataDownloader
from datetime import datetime
import json
import os


def example_basic_usage():
    """Basic example: Download top 10 coins."""
    print("=== Basic Usage Example ===")
    
    # Create downloader with custom settings
    # Will automatically use COINGECKO_API_KEY env variable if set
    downloader = CryptoDataDownloader(
        output_dir="example_crypto_data",
        rate_limit_delay=1.2
    )
    
    # Or explicitly provide API key:
    # downloader = CryptoDataDownloader(
    #     output_dir="example_crypto_data",
    #     rate_limit_delay=1.2,
    #     api_key="your-api-key-here"
    # )
    
    # Download top 10 coins (for demonstration)
    summary = downloader.download_top_coins_data(limit=10)
    
    print("\nDownload Summary:")
    print(f"Total coins: {summary['total_coins']}")
    print(f"Successful: {summary['successful_downloads']}")
    print(f"Failed: {summary['failed_downloads']}")
    print(f"Duration: {summary['duration_seconds']:.2f} seconds")


def example_single_coin():
    """Example: Download data for a single coin."""
    print("\n=== Single Coin Example ===")
    
    downloader = CryptoDataDownloader(output_dir="single_coin_data")
    
    # First, get the coin info from top coins
    top_coins = downloader.get_top_coins_by_market_cap(limit=5)
    
    if top_coins:
        # Download data for the first coin (usually Bitcoin)
        bitcoin = top_coins[0]
        print(f"Downloading data for {bitcoin['name']} ({bitcoin['symbol'].upper()})")
        
        result = downloader.download_coin_data(bitcoin)
        
        if result:
            print(f"Successfully downloaded {result['data_points']} data points")
            print(f"Date range: {result['inception_date']} to {result['download_date']}")


def example_custom_date_range():
    """Example: Get historical data for a custom date range."""
    print("\n=== Custom Date Range Example ===")
    
    downloader = CryptoDataDownloader()
    
    # Define custom date range (last 30 days from today)
    to_date = datetime.now()
    from_date = datetime(to_date.year, to_date.month - 1 if to_date.month > 1 else 12, 
                        to_date.day, to_date.hour, to_date.minute, to_date.second)
    if to_date.month == 1:
        from_date = from_date.replace(year=to_date.year - 1)
    
    from_timestamp = int(from_date.timestamp())
    to_timestamp = int(to_date.timestamp())
    
    print(f"Fetching Bitcoin data from {from_date.date()} to {to_date.date()}")
    
    try:
        data = downloader.get_historical_data('bitcoin', from_timestamp, to_timestamp)
        
        print(f"Retrieved {len(data['prices'])} price points")
        
        if data['prices']:
            first_price = data['prices'][0]
            last_price = data['prices'][-1]
            
            print(f"First price: ${first_price[1]:,.2f} on {datetime.fromtimestamp(first_price[0]/1000).date()}")
            print(f"Last price: ${last_price[1]:,.2f} on {datetime.fromtimestamp(last_price[0]/1000).date()}")
    except Exception as e:
        print(f"Error: {e}")


def example_analyze_downloaded_data():
    """Example: Analyze downloaded data."""
    print("\n=== Data Analysis Example ===")
    
    import os
    
    # Check if we have any downloaded data
    json_dir = "crypto_historical_data/json"
    
    if os.path.exists(json_dir):
        json_files = [f for f in os.listdir(json_dir) if f.endswith('.json') and f != 'download_summary.json']
        
        if json_files:
            # Load and analyze the first available coin data
            with open(os.path.join(json_dir, json_files[0]), 'r') as f:
                coin_data = json.load(f)
            
            print(f"Analyzing {coin_data['name']} ({coin_data['symbol'].upper()})")
            print(f"Market Cap Rank: #{coin_data['current_rank']}")
            print(f"Data Points: {coin_data['data_points']}")
            
            # Calculate some statistics
            prices = [p[1] for p in coin_data['historical_data']['prices']]
            if prices:
                print(f"Min Price: ${min(prices):,.2f}")
                print(f"Max Price: ${max(prices):,.2f}")
                print(f"Current Price: ${prices[-1]:,.2f}")
                
                # Calculate price change
                if len(prices) > 1:
                    price_change = ((prices[-1] - prices[0]) / prices[0]) * 100
                    print(f"Total Price Change: {price_change:+.2f}%")
        else:
            print("No downloaded data found. Run the main script first.")
    else:
        print("No data directory found. Run the main script first.")


def example_search_specific_coin():
    """Example: Search for a specific coin."""
    print("\n=== Search Specific Coin Example ===")
    
    downloader = CryptoDataDownloader()
    
    # Get list of all available coins
    print("Searching for Cardano (ADA)...")
    
    # Get top 200 coins to increase chances of finding it
    top_coins = downloader.get_top_coins_by_market_cap(limit=200)
    
    # Search for Cardano
    cardano = next((coin for coin in top_coins if coin['symbol'] == 'ada'), None)
    
    if cardano:
        print(f"Found {cardano['name']}!")
        print(f"Rank: #{cardano['market_cap_rank']}")
        print(f"Current Price: ${cardano.get('current_price', 0):,.4f}")
        print(f"Market Cap: ${cardano.get('market_cap', 0):,.0f}")
        
        # Download its data
        print("\nDownloading historical data...")
        result = downloader.download_coin_data(cardano)
        
        if result:
            print(f"Successfully downloaded {result['data_points']} data points")
    else:
        print("Cardano not found in top 200 coins")


if __name__ == "__main__":
    # Comment/uncomment the examples you want to run
    
    # Basic usage - download top 10 coins
    # example_basic_usage()
    
    # Download single coin
    # example_single_coin()
    
    # Custom date range
    example_custom_date_range()
    
    # Analyze downloaded data
    # example_analyze_downloaded_data()
    
    # Search for specific coin
    # example_search_specific_coin()