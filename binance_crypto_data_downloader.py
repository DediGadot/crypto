#!/usr/bin/env python3
"""
Cryptocurrency Historical Data Downloader - Binance Edition

Downloads historical data for top cryptocurrencies from Binance API
from their listing date to current day using free Binance API.
"""

import json
import csv
import os
import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging
import requests

from binance.spot import Spot


class BinanceCryptoDataDownloader:
    """Downloads historical cryptocurrency data from Binance API."""
    
    def __init__(self, output_dir: str = "binance_crypto_data", rate_limit_delay: float = 0.2):
        """
        Initialize the downloader.
        
        Args:
            output_dir: Directory to save downloaded data
            rate_limit_delay: Delay between API calls to respect rate limits
        """
        self.client = Spot()
        self.output_dir = output_dir
        self.rate_limit_delay = rate_limit_delay
        self.logger = self._setup_logger()
        
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, "json"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "csv"), exist_ok=True)
        
        # Binance kline intervals
        self.intervals = {
            '1m': '1 minute',
            '3m': '3 minutes',
            '5m': '5 minutes',
            '15m': '15 minutes',
            '30m': '30 minutes',
            '1h': '1 hour',
            '2h': '2 hours',
            '4h': '4 hours',
            '6h': '6 hours',
            '8h': '8 hours',
            '12h': '12 hours',
            '1d': '1 day',
            '3d': '3 days',
            '1w': '1 week',
            '1M': '1 month'
        }
        
        self.logger.info("Initialized Binance Crypto Data Downloader")
    
    def _setup_logger(self) -> logging.Logger:
        """Set up logging configuration."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        # Console handler
        if not logger.handlers:  # Avoid duplicate handlers
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            logger.addHandler(ch)
        
        return logger
    
    def get_exchange_info(self) -> Dict[str, Any]:
        """
        Get exchange information including all trading pairs.
        
        Returns:
            Exchange information dictionary
        """
        try:
            self.logger.info("Fetching exchange information...")
            exchange_info = self.client.exchange_info()
            time.sleep(self.rate_limit_delay)
            return exchange_info
        except Exception as e:
            self.logger.error(f"Error fetching exchange info: {e}")
            raise
    
    def get_top_trading_pairs_by_volume(self, limit: int = 100) -> List[Dict[str, Any]]:
        """
        Get top trading pairs by 24h volume (USDT pairs only for consistency).
        
        Args:
            limit: Number of top pairs to retrieve
            
        Returns:
            List of trading pair data
        """
        try:
            self.logger.info(f"Fetching 24h ticker statistics...")
            
            # Get 24h ticker statistics for all symbols
            ticker_data = self.client.ticker_24hr()
            time.sleep(self.rate_limit_delay)
            
            # Filter for USDT pairs and sort by volume
            usdt_pairs = []
            for ticker in ticker_data:
                symbol = ticker['symbol']
                if symbol.endswith('USDT') and ticker['count'] > 1000:  # Active pairs only
                    try:
                        volume_usdt = float(ticker['quoteVolume'])
                        if volume_usdt > 1000000:  # At least $1M daily volume
                            ticker['volumeUsdt'] = volume_usdt
                            ticker['baseAsset'] = symbol.replace('USDT', '')
                            usdt_pairs.append(ticker)
                    except (ValueError, KeyError):
                        continue
            
            # Sort by volume and get top pairs
            usdt_pairs.sort(key=lambda x: x['volumeUsdt'], reverse=True)
            top_pairs = usdt_pairs[:limit]
            
            self.logger.info(f"Found {len(top_pairs)} top USDT trading pairs")
            return top_pairs
            
        except Exception as e:
            self.logger.error(f"Error fetching top trading pairs: {e}")
            raise
    
    def get_symbol_info(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get detailed information about a trading symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            
        Returns:
            Symbol information or None if not found
        """
        try:
            exchange_info = self.get_exchange_info()
            
            for symbol_info in exchange_info['symbols']:
                if symbol_info['symbol'] == symbol:
                    return symbol_info
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting symbol info for {symbol}: {e}")
            return None
    
    def get_klines_data(self, symbol: str, interval: str = '1d', 
                       start_time: Optional[int] = None, 
                       end_time: Optional[int] = None,
                       limit: int = 1000) -> List[List]:
        """
        Get historical klines (candlestick) data.
        
        Args:
            symbol: Trading symbol
            interval: Kline interval (1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M)
            start_time: Start time timestamp in milliseconds
            end_time: End time timestamp in milliseconds
            limit: Number of records to retrieve (max 1000)
            
        Returns:
            List of kline data
        """
        try:
            params = {
                'symbol': symbol,
                'interval': interval,
                'limit': limit
            }
            
            if start_time:
                params['startTime'] = start_time
            if end_time:
                params['endTime'] = end_time
            
            klines = self.client.klines(**params)
            time.sleep(self.rate_limit_delay)
            
            return klines
            
        except Exception as e:
            self.logger.error(f"Error fetching klines for {symbol}: {e}")
            raise
    
    def get_all_historical_data(self, symbol: str, interval: str = '1d', 
                               start_date: Optional[datetime] = None) -> List[List]:
        """
        Get all historical data for a symbol from start_date to present.
        
        Args:
            symbol: Trading symbol
            interval: Kline interval
            start_date: Start date (if None, gets all available data)
            
        Returns:
            Complete historical klines data
        """
        all_klines = []
        
        # If no start date provided, try to get data from as far back as possible
        if start_date is None:
            start_date = datetime(2017, 7, 1)  # Binance launched in July 2017
        
        current_start = int(start_date.timestamp() * 1000)
        end_time = int(datetime.now().timestamp() * 1000)
        
        self.logger.info(f"Downloading historical data for {symbol} from {start_date.date()} to present...")
        
        while current_start < end_time:
            try:
                # Get batch of klines
                klines = self.get_klines_data(
                    symbol=symbol,
                    interval=interval,
                    start_time=current_start,
                    limit=1000
                )
                
                if not klines:
                    break
                
                all_klines.extend(klines)
                
                # Update start time for next batch
                last_kline_time = klines[-1][0]  # Open time of last kline
                current_start = last_kline_time + 1
                
                # If we got less than 1000 records, we've reached the end
                if len(klines) < 1000:
                    break
                
                self.logger.info(f"Downloaded {len(all_klines)} records so far for {symbol}...")
                
            except Exception as e:
                self.logger.error(f"Error downloading batch for {symbol}: {e}")
                break
        
        self.logger.info(f"Completed download: {len(all_klines)} total records for {symbol}")
        return all_klines
    
    def save_to_json(self, data: Dict, filename: str):
        """Save data to JSON file."""
        filepath = os.path.join(self.output_dir, "json", f"{filename}.json")
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
        self.logger.info(f"Saved JSON data to {filepath}")
    
    def save_klines_to_csv(self, klines_data: List[List], symbol: str):
        """Save klines data to CSV file."""
        filepath = os.path.join(self.output_dir, "csv", f"{symbol.lower()}_klines.csv")
        
        # Prepare data for CSV
        rows = []
        for kline in klines_data:
            rows.append({
                'timestamp': kline[0],
                'date': datetime.fromtimestamp(kline[0] / 1000, tz=timezone.utc).isoformat(),
                'open': float(kline[1]),
                'high': float(kline[2]),
                'low': float(kline[3]),
                'close': float(kline[4]),
                'volume': float(kline[5]),
                'close_time': kline[6],
                'quote_asset_volume': float(kline[7]),
                'number_of_trades': int(kline[8]),
                'taker_buy_base_asset_volume': float(kline[9]),
                'taker_buy_quote_asset_volume': float(kline[10])
            })
        
        # Write to CSV (always create file, even if empty)
        with open(filepath, 'w', newline='') as f:
            fieldnames = [
                'timestamp', 'date', 'open', 'high', 'low', 'close', 'volume',
                'close_time', 'quote_asset_volume', 'number_of_trades',
                'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume'
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            if rows:
                writer.writerows(rows)
        
        self.logger.info(f"Saved CSV data to {filepath} ({len(rows)} rows)")
    
    def download_symbol_data(self, ticker_info: Dict[str, Any], interval: str = '1d') -> Optional[Dict[str, Any]]:
        """
        Download all historical data for a single symbol.
        
        Args:
            ticker_info: Ticker information from 24h ticker
            interval: Kline interval
            
        Returns:
            Downloaded data package or None if failed
        """
        symbol = ticker_info['symbol']
        base_asset = ticker_info['baseAsset']
        
        try:
            self.logger.info(f"Processing {symbol} ({base_asset})...")
            
            # Get symbol info to check listing date
            symbol_info = self.get_symbol_info(symbol)
            if not symbol_info:
                self.logger.warning(f"Could not get symbol info for {symbol}")
                return None
            
            # Get historical klines data
            klines_data = self.get_all_historical_data(symbol, interval)
            
            if not klines_data:
                self.logger.warning(f"No klines data found for {symbol}")
                return None
            
            # Calculate some statistics
            first_kline = klines_data[0]
            last_kline = klines_data[-1]
            
            first_date = datetime.fromtimestamp(first_kline[0] / 1000, tz=timezone.utc)
            last_date = datetime.fromtimestamp(last_kline[0] / 1000, tz=timezone.utc)
            
            # Prepare complete data package
            complete_data = {
                'symbol': symbol,
                'base_asset': base_asset,
                'quote_asset': 'USDT',
                'interval': interval,
                'download_date': datetime.now().isoformat(),
                'first_date': first_date.isoformat(),
                'last_date': last_date.isoformat(),
                'total_records': len(klines_data),
                'current_price': float(ticker_info['lastPrice']),
                'volume_24h': float(ticker_info['volume']),
                'quote_volume_24h': float(ticker_info['quoteVolume']),
                'price_change_24h': float(ticker_info['priceChange']),
                'price_change_percent_24h': float(ticker_info['priceChangePercent']),
                'symbol_info': symbol_info,
                'klines_data': klines_data
            }
            
            # Save data
            self.save_to_json(complete_data, f"{symbol.lower()}_data")
            self.save_klines_to_csv(klines_data, symbol)
            
            return complete_data
            
        except Exception as e:
            self.logger.error(f"Failed to download data for {symbol}: {e}")
            return None
    
    def download_top_symbols_data(self, limit: int = 100, interval: str = '1d') -> Dict[str, Any]:
        """
        Download historical data for top symbols by volume.
        
        Args:
            limit: Number of top symbols to download
            interval: Kline interval for historical data
            
        Returns:
            Summary of download results
        """
        start_time = datetime.now()
        
        # Get top trading pairs
        top_pairs = self.get_top_trading_pairs_by_volume(limit)
        
        if not top_pairs:
            raise ValueError("Failed to fetch top trading pairs")
        
        self.logger.info(f"Found {len(top_pairs)} pairs to process")
        
        # Download data for each pair
        successful_downloads = []
        failed_downloads = []
        
        for i, ticker_info in enumerate(top_pairs, 1):
            symbol = ticker_info['symbol']
            
            self.logger.info(f"\nProcessing symbol {i}/{len(top_pairs)}: {symbol}")
            
            result = self.download_symbol_data(ticker_info, interval)
            
            if result:
                successful_downloads.append(symbol)
            else:
                failed_downloads.append(symbol)
        
        # Prepare summary
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        summary = {
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'duration_seconds': duration,
            'total_symbols': len(top_pairs),
            'successful_downloads': len(successful_downloads),
            'failed_downloads': len(failed_downloads),
            'successful_symbols': successful_downloads,
            'failed_symbols': failed_downloads,
            'interval': interval,
            'output_directory': self.output_dir
        }
        
        # Save summary
        self.save_to_json(summary, 'download_summary')
        
        self.logger.info("\n" + "="*50)
        self.logger.info(f"Download completed in {duration:.2f} seconds")
        self.logger.info(f"Successful: {len(successful_downloads)}/{len(top_pairs)}")
        self.logger.info(f"Failed: {len(failed_downloads)}/{len(top_pairs)}")
        self.logger.info(f"Data saved to: {self.output_dir}")
        
        return summary
    
    def get_available_symbols(self) -> List[str]:
        """Get list of all available USDT trading pairs."""
        try:
            exchange_info = self.get_exchange_info()
            usdt_symbols = []
            
            for symbol_info in exchange_info['symbols']:
                if (symbol_info['symbol'].endswith('USDT') and 
                    symbol_info['status'] == 'TRADING'):
                    usdt_symbols.append(symbol_info['symbol'])
            
            return sorted(usdt_symbols)
            
        except Exception as e:
            self.logger.error(f"Error getting available symbols: {e}")
            return []


def main():
    """Main function to run the downloader."""
    # Create downloader instance
    downloader = BinanceCryptoDataDownloader(
        output_dir="binance_historical_data",
        rate_limit_delay=0.1  # Binance is more generous with rate limits
    )
    
    # Download data for top 100 symbols
    try:
        summary = downloader.download_top_symbols_data(
            limit=100, 
            interval='1d'  # Daily klines - good balance of detail and data size
        )
        print("\nDownload Summary:")
        print(json.dumps(summary, indent=2))
    except Exception as e:
        print(f"Error during download: {e}")
        raise


if __name__ == "__main__":
    main()