#!/usr/bin/env python3
"""
Market Cap Based Coin Selection Script

This script fetches the current top N cryptocurrencies by market capitalization
and returns the list of symbols that have available historical data.
"""

import requests
import json
import sys
import os
from pathlib import Path
from typing import List, Set
import argparse

def get_available_symbols(data_directory: str = "binance_historical_data/json") -> Set[str]:
    """Get list of available symbols from historical data directory."""
    data_path = Path(data_directory)
    if not data_path.exists():
        print(f"Warning: Data directory {data_directory} not found")
        return set()
    
    available_symbols = set()
    for file_path in data_path.glob("*_data.json"):
        # Extract symbol from filename (e.g., btcusdt_data.json -> BTCUSDT)
        symbol = file_path.stem.replace("_data", "").upper()
        available_symbols.add(symbol)
    
    return available_symbols

def fetch_top_coins_coingecko(n: int) -> List[str]:
    """Fetch top N coins by market cap from CoinGecko API."""
    try:
        url = "https://api.coingecko.com/api/v3/coins/markets"
        params = {
            'vs_currency': 'usd',
            'order': 'market_cap_desc',
            'per_page': min(n * 2, 250),  # Get more to account for filtering
            'page': 1,
            'sparkline': False
        }
        
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        
        coins = response.json()
        symbols = []
        
        for coin in coins:
            symbol = coin['symbol'].upper()
            # Convert to USDT pair format (common Binance format)
            if symbol != 'USDT':  # Don't include USDT itself
                symbols.append(f"{symbol}USDT")
        
        return symbols[:n * 2]  # Return extra to account for filtering
        
    except Exception as e:
        print(f"Error fetching from CoinGecko: {e}")
        return []

def fetch_top_coins_coinmarketcap(n: int) -> List[str]:
    """Fetch top N coins by market cap from CoinMarketCap API (requires API key)."""
    # This would require API key setup, fallback for now
    print("CoinMarketCap API requires authentication - using fallback method")
    return []

def get_fallback_top_coins(n: int) -> List[str]:
    """Fallback list of top cryptocurrencies by market cap."""
    # Static list of top cryptocurrencies as fallback
    top_coins = [
        "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT", 
        "DOGEUSDT", "DOTUSDT", "MATICUSDT", "LTCUSDT", "AVAXUSDT", "SHIBUSDT",
        "TRXUSDT", "ATOMUSDT", "ETCUSDT", "LINKUSDT", "NEARUSDT", "UNIUSDT", 
        "XLMUSDT", "ALGOUSDT", "VETUSDT", "ICPUSDT", "FILUSDT", "HBARUSDT",
        "APTUSDT", "QNTUSDT", "LDOUSDT", "ARBUSDT", "OPUSDT", "INJUSDT",
        "STXUSDT", "TIAUSDT", "SEIUSDT", "PEPEUSDT", "RNDRUSDT", "FETUSDT",
        "GRTUSDT", "IMXUSDT", "ARUSDT", "MKRUSDT", "FLOKIUSDT", "ROSESUSDT",
        "KASUSDT", "MANAUSDT", "SANDUSDT", "AXSUSDT", "THETAUSDT", "FLOWUSDT",
        "FTMUSDT", "EGLDUSDT"
    ]
    return top_coins[:n]

def main():
    parser = argparse.ArgumentParser(description='Get top N cryptocurrencies by market cap')
    parser.add_argument('--count', '-n', type=int, default=50, 
                       help='Number of top coins to fetch (default: 50)')
    parser.add_argument('--data-dir', default='binance_historical_data/json',
                       help='Directory containing historical data files')
    parser.add_argument('--output-format', choices=['json', 'text', 'space'], 
                       default='space', help='Output format (default: space-separated)')
    parser.add_argument('--filter-available', action='store_true', default=True,
                       help='Filter to only coins with available historical data')
    
    args = parser.parse_args()
    
    # Get available symbols if filtering is enabled
    available_symbols = set()
    if args.filter_available:
        available_symbols = get_available_symbols(args.data_dir)
        if not available_symbols:
            print(f"Warning: No data files found in {args.data_dir}", file=sys.stderr)
    
    # Try to fetch from CoinGecko first
    top_coins = fetch_top_coins_coingecko(args.count)
    
    # If that fails, use fallback
    if not top_coins:
        print("Falling back to static top coins list", file=sys.stderr)
        top_coins = get_fallback_top_coins(args.count)
    
    # Filter to only available symbols if requested
    if args.filter_available and available_symbols:
        filtered_coins = [coin for coin in top_coins if coin in available_symbols]
        if len(filtered_coins) < args.count:
            print(f"Warning: Only {len(filtered_coins)} of top {args.count} coins have available data", 
                  file=sys.stderr)
        top_coins = filtered_coins[:args.count]
    else:
        top_coins = top_coins[:args.count]
    
    # Output in requested format
    if args.output_format == 'json':
        print(json.dumps(top_coins))
    elif args.output_format == 'text':
        for coin in top_coins:
            print(coin)
    else:  # space-separated
        print(' '.join(top_coins))
    
    return 0

if __name__ == '__main__':
    sys.exit(main())