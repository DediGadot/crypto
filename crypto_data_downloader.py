#!/usr/bin/env python3
"""
Cryptocurrency Historical Data Downloader

Downloads historical data for top 100 cryptocurrencies by market cap
from their inception to current day using CoinGecko API.
"""

import json
import csv
import os
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple, Any
import logging

from pycoingecko import CoinGeckoAPI


class CryptoDataDownloader:
    """Downloads historical cryptocurrency data from CoinGecko API."""
    
    def __init__(self, output_dir: str = "crypto_data", rate_limit_delay: float = 1.2, api_key: Optional[str] = None):
        """
        Initialize the downloader.
        
        Args:
            output_dir: Directory to save downloaded data
            rate_limit_delay: Delay between API calls to respect rate limits
            api_key: CoinGecko API key (if not provided, will check COINGECKO_API_KEY env variable)
        """
        # Get API key from parameter or environment variable
        if api_key is None:
            api_key = os.environ.get('COINGECKO_API_KEY')
        
        # Initialize CoinGecko API client
        self.logger = self._setup_logger()
        if api_key:
            # All keys starting with CG- are treated as demo keys by default
            # Users can manually specify if they have a Pro key by using a different approach
            try:
                # First try as demo key (uses standard API endpoint)
                self.cg = CoinGeckoAPI(demo_api_key=api_key)
                self.logger.info("Using CoinGecko Demo API key")
            except Exception as e:
                self.logger.warning(f"Demo API initialization failed: {e}")
                try:
                    # Fallback to Pro API if demo fails
                    self.cg = CoinGeckoAPI(api_key=api_key)
                    self.logger.info("Using CoinGecko Pro API key")
                except Exception as e2:
                    self.logger.error(f"Both Demo and Pro API initialization failed: {e2}")
                    # Fallback to public API
                    self.cg = CoinGeckoAPI()
                    self.logger.warning("Falling back to Public API")
        else:
            self.cg = CoinGeckoAPI()
            self.logger.info("Using CoinGecko Public API (no key provided)")
        
        self.output_dir = output_dir
        self.rate_limit_delay = rate_limit_delay
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "json"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "csv"), exist_ok=True)
    
    def _setup_logger(self) -> logging.Logger:
        """Set up logging configuration."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        
        return logger
    
    def get_top_coins_by_market_cap(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get top coins by market capitalization.
        
        Args:
            limit: Number of top coins to retrieve
            
        Returns:
            List of coin data dictionaries
        """
        self.logger.info(f"Fetching top {limit} coins by market cap...")
        
        try:
            coins = self.cg.get_coins_markets(
                vs_currency='usd',
                order='market_cap_desc',
                per_page=limit,
                page=1,
                sparkline=False
            )
            time.sleep(self.rate_limit_delay)
            return coins
        except Exception as e:
            self.logger.error(f"Error fetching top coins: {e}")
            raise
    
    def get_coin_info(self, coin_id: str) -> Dict[str, Any]:
        """
        Get detailed information about a coin including genesis date.
        
        Args:
            coin_id: CoinGecko coin ID
            
        Returns:
            Coin information dictionary
        """
        try:
            coin_data = self.cg.get_coin_by_id(
                id=coin_id,
                localization=False,
                tickers=False,
                market_data=False,
                community_data=False,
                developer_data=False,
                sparkline=False
            )
            time.sleep(self.rate_limit_delay)
            return coin_data
        except Exception as e:
            self.logger.error(f"Error fetching coin info for {coin_id}: {e}")
            raise
    
    def get_historical_data(self, coin_id: str, from_timestamp: int, to_timestamp: int) -> Dict[str, List]:
        """
        Get historical price, market cap, and volume data.
        
        Args:
            coin_id: CoinGecko coin ID
            from_timestamp: Start timestamp (Unix)
            to_timestamp: End timestamp (Unix)
            
        Returns:
            Dictionary with 'prices', 'market_caps', and 'total_volumes' lists
        """
        try:
            data = self.cg.get_coin_market_chart_range_by_id(
                id=coin_id,
                vs_currency='usd',
                from_timestamp=from_timestamp,
                to_timestamp=to_timestamp
            )
            time.sleep(self.rate_limit_delay)
            return data
        except Exception as e:
            self.logger.error(f"Error fetching historical data for {coin_id}: {e}")
            raise
    
    def get_coin_inception_date(self, coin_id: str) -> Optional[datetime]:
        """
        Get the inception/genesis date of a coin.
        
        Args:
            coin_id: CoinGecko coin ID
            
        Returns:
            Inception date as datetime or None if not available
        """
        try:
            coin_info = self.get_coin_info(coin_id)
            genesis_date = coin_info.get('genesis_date')
            
            if genesis_date:
                return datetime.strptime(genesis_date, '%Y-%m-%d')
            else:
                # If no genesis date, try to get the earliest available data
                # Use a reasonable default (e.g., 2009 for very old coins)
                self.logger.warning(f"No genesis date found for {coin_id}, using default")
                return datetime(2009, 1, 1)
        except Exception as e:
            self.logger.error(f"Error getting inception date for {coin_id}: {e}")
            return datetime(2013, 1, 1)  # Default fallback
    
    def save_to_json(self, data: Dict, filename: str):
        """Save data to JSON file."""
        filepath = os.path.join(self.output_dir, "json", f"{filename}.json")
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        self.logger.info(f"Saved JSON data to {filepath}")
    
    def save_to_csv(self, data: Dict, coin_id: str, coin_symbol: str):
        """Save historical data to CSV file."""
        filepath = os.path.join(self.output_dir, "csv", f"{coin_id}_{coin_symbol}.csv")
        
        # Prepare data for CSV
        rows = []
        prices = data.get('prices', [])
        market_caps = data.get('market_caps', [])
        volumes = data.get('total_volumes', [])
        
        # Create a dictionary keyed by timestamp for easier matching
        market_cap_dict = {item[0]: item[1] for item in market_caps}
        volume_dict = {item[0]: item[1] for item in volumes}
        
        for price_item in prices:
            timestamp = price_item[0]
            price = price_item[1]
            market_cap = market_cap_dict.get(timestamp, None)
            volume = volume_dict.get(timestamp, None)
            
            rows.append({
                'timestamp': timestamp,
                'date': datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc).isoformat(),
                'price_usd': price,
                'market_cap_usd': market_cap,
                'volume_usd': volume
            })
        
        # Write to CSV (always create file, even if empty)
        with open(filepath, 'w', newline='') as f:
            fieldnames = ['timestamp', 'date', 'price_usd', 'market_cap_usd', 'volume_usd']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            if rows:
                writer.writerows(rows)
        self.logger.info(f"Saved CSV data to {filepath} ({len(rows)} rows)")
    
    def download_coin_data(self, coin: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Download all historical data for a single coin.
        
        Args:
            coin: Coin data dictionary from market data
            
        Returns:
            Downloaded data or None if failed
        """
        coin_id = coin['id']
        coin_symbol = coin['symbol']
        
        try:
            self.logger.info(f"Processing {coin_id} ({coin_symbol.upper()})...")
            
            # Get inception date
            inception_date = self.get_coin_inception_date(coin_id)
            from_timestamp = int(inception_date.timestamp())
            to_timestamp = int(datetime.now().timestamp())
            
            self.logger.info(f"Downloading data from {inception_date.date()} to today...")
            
            # Get historical data
            historical_data = self.get_historical_data(coin_id, from_timestamp, to_timestamp)
            
            # Prepare complete data package
            complete_data = {
                'coin_id': coin_id,
                'symbol': coin_symbol,
                'name': coin['name'],
                'current_rank': coin['market_cap_rank'],
                'inception_date': inception_date.isoformat(),
                'download_date': datetime.now().isoformat(),
                'data_points': len(historical_data.get('prices', [])),
                'historical_data': historical_data
            }
            
            # Save data
            self.save_to_json(complete_data, f"{coin_id}_{coin_symbol}")
            self.save_to_csv(historical_data, coin_id, coin_symbol)
            
            return complete_data
            
        except Exception as e:
            self.logger.error(f"Failed to download data for {coin_id}: {e}")
            return None
    
    def download_top_coins_data(self, limit: int = 100) -> Dict[str, Any]:
        """
        Download historical data for top coins by market cap.
        
        Args:
            limit: Number of top coins to download
            
        Returns:
            Summary of download results
        """
        start_time = datetime.now()
        
        # Get top coins
        top_coins = self.get_top_coins_by_market_cap(limit)
        
        if not top_coins:
            raise ValueError("Failed to fetch top coins")
        
        self.logger.info(f"Found {len(top_coins)} coins to process")
        
        # Download data for each coin
        successful_downloads = []
        failed_downloads = []
        
        for i, coin in enumerate(top_coins, 1):
            self.logger.info(f"\nProcessing coin {i}/{len(top_coins)}")
            
            result = self.download_coin_data(coin)
            
            if result:
                successful_downloads.append(coin['id'])
            else:
                failed_downloads.append(coin['id'])
            
            # Add extra delay every 10 requests to be nice to the API
            if i % 10 == 0:
                self.logger.info("Taking a break to respect rate limits...")
                time.sleep(5)
        
        # Prepare summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        summary = {
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'duration_seconds': duration,
            'total_coins': len(top_coins),
            'successful_downloads': len(successful_downloads),
            'failed_downloads': len(failed_downloads),
            'successful_coins': successful_downloads,
            'failed_coins': failed_downloads,
            'output_directory': self.output_dir
        }
        
        # Save summary
        self.save_to_json(summary, 'download_summary')
        
        self.logger.info("\n" + "="*50)
        self.logger.info(f"Download completed in {duration:.2f} seconds")
        self.logger.info(f"Successful: {len(successful_downloads)}/{len(top_coins)}")
        self.logger.info(f"Failed: {len(failed_downloads)}/{len(top_coins)}")
        self.logger.info(f"Data saved to: {self.output_dir}")
        
        return summary


def main():
    """Main function to run the downloader."""
    # Create downloader instance
    downloader = CryptoDataDownloader(
        output_dir="crypto_historical_data",
        rate_limit_delay=1.5  # Be conservative with rate limits
    )
    
    # Download data for top 100 coins
    try:
        summary = downloader.download_top_coins_data(limit=100)
        print("\nDownload Summary:")
        print(json.dumps(summary, indent=2))
    except Exception as e:
        print(f"Error during download: {e}")
        raise


if __name__ == "__main__":
    main()