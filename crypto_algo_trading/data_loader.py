"""
Data Loader Module for Crypto Algorithmic Trading

This module handles loading and preprocessing of Binance historical data
from JSON files into pandas DataFrames suitable for technical analysis.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataLoader:
    """
    Data loader for Binance historical cryptocurrency data.
    
    Handles loading JSON files containing OHLCV data and converting them
    into pandas DataFrames with proper datetime indexing and data types.
    """
    
    def __init__(self, data_directory: str = "binance_historical_data/json"):
        """
        Initialize DataLoader.
        
        Args:
            data_directory: Path to directory containing Binance JSON data files
        """
        self.data_directory = Path(data_directory)
        self.symbol_data = {}
        self._validate_directory()
        
    def _validate_directory(self):
        """Validate that the data directory exists and contains data files."""
        if not self.data_directory.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_directory}")
        
        json_files = list(self.data_directory.glob("*_data.json"))
        if not json_files:
            raise FileNotFoundError(f"No data files found in {self.data_directory}")
        
        logger.info(f"Found {len(json_files)} data files in {self.data_directory}")
    
    def get_available_symbols(self) -> List[str]:
        """
        Get list of available trading symbols.
        
        Returns:
            List of available symbol names (e.g., ['BTCUSDT', 'ETHUSDT', ...])
        """
        json_files = list(self.data_directory.glob("*_data.json"))
        symbols = []
        
        for file_path in json_files:
            # Extract symbol from filename (e.g., btcusdt_data.json -> BTCUSDT)
            symbol = file_path.stem.replace("_data", "").upper()
            symbols.append(symbol)
        
        return sorted(symbols)
    
    def load_symbol_data(self, symbol: str) -> pd.DataFrame:
        """
        Load OHLCV data for a specific symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            
        Returns:
            DataFrame with OHLCV data and datetime index
            
        Raises:
            FileNotFoundError: If symbol data file doesn't exist
            ValueError: If data format is invalid
        """
        symbol_upper = symbol.upper()
        symbol_lower = symbol.lower()
        
        # Try to find the file with different case variations
        possible_files = [
            self.data_directory / f"{symbol_lower}_data.json",
            self.data_directory / f"{symbol_upper}_data.json",
            self.data_directory / f"{symbol}_data.json"
        ]
        
        file_path = None
        for path in possible_files:
            if path.exists():
                file_path = path
                break
        
        if file_path is None:
            raise FileNotFoundError(f"Data file for symbol {symbol} not found")
        
        logger.info(f"Loading data for {symbol} from {file_path}")
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Extract klines data
            if 'klines_data' not in data:
                raise ValueError(f"No klines_data found in {file_path}")
            
            klines = data['klines_data']
            
            # Convert to DataFrame
            df = self._convert_klines_to_dataframe(klines, symbol_upper)
            
            # Cache the data
            self.symbol_data[symbol_upper] = df
            
            logger.info(f"Loaded {len(df)} records for {symbol_upper}")
            return df
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in {file_path}: {e}")
        except Exception as e:
            raise ValueError(f"Error loading data for {symbol}: {e}")
    
    def _convert_klines_to_dataframe(self, klines: List[List], symbol: str) -> pd.DataFrame:
        """
        Convert Binance klines data to pandas DataFrame.
        
        Binance kline format:
        [
            timestamp_open,      # 0: Open time
            open_price,          # 1: Open price
            high_price,          # 2: High price  
            low_price,           # 3: Low price
            close_price,         # 4: Close price
            volume,              # 5: Volume
            timestamp_close,     # 6: Close time
            quote_volume,        # 7: Quote asset volume
            num_trades,          # 8: Number of trades
            taker_buy_volume,    # 9: Taker buy base asset volume
            taker_buy_quote_vol, # 10: Taker buy quote asset volume
            ignore               # 11: Ignore
        ]
        
        Args:
            klines: List of kline data from Binance
            symbol: Trading symbol name
            
        Returns:
            DataFrame with proper columns and datetime index
        """
        if not klines:
            raise ValueError("Empty klines data")
        
        # Define column names
        columns = [
            'open_time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'num_trades', 
            'taker_buy_volume', 'taker_buy_quote_volume', 'ignore'
        ]
        
        # Convert to DataFrame
        df = pd.DataFrame(klines, columns=columns)
        
        # Convert timestamps to datetime
        df['open_time'] = pd.to_datetime(df['open_time'], unit='ms')
        df['close_time'] = pd.to_datetime(df['close_time'], unit='ms')
        
        # Convert price and volume columns to float
        price_volume_cols = ['open', 'high', 'low', 'close', 'volume', 
                           'quote_volume', 'taker_buy_volume', 'taker_buy_quote_volume']
        
        for col in price_volume_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Convert num_trades to int
        df['num_trades'] = pd.to_numeric(df['num_trades'], errors='coerce').astype('Int64')
        
        # Set datetime index
        df.set_index('open_time', inplace=True)
        
        # Add symbol column
        df['symbol'] = symbol
        
        # Sort by datetime index
        df.sort_index(inplace=True)
        
        # Remove any duplicate timestamps
        df = df[~df.index.duplicated(keep='first')]
        
        # Validate data
        self._validate_dataframe(df, symbol)
        
        return df
    
    def _validate_dataframe(self, df: pd.DataFrame, symbol: str):
        """
        Validate the loaded DataFrame for common issues.
        
        Args:
            df: DataFrame to validate
            symbol: Symbol name for error messages
        """
        if df.empty:
            raise ValueError(f"Empty DataFrame for {symbol}")
        
        # Check for required OHLCV columns
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns for {symbol}: {missing_cols}")
        
        # Check for null values in OHLCV data
        null_counts = df[required_cols].isnull().sum()
        if null_counts.any():
            logger.warning(f"Found null values in {symbol}: {null_counts.to_dict()}")
        
        # Validate OHLC relationships
        invalid_ohlc = (
            (df['high'] < df['low']) |
            (df['high'] < df['open']) |
            (df['high'] < df['close']) |
            (df['low'] > df['open']) |
            (df['low'] > df['close'])
        )
        
        if invalid_ohlc.any():
            logger.warning(f"Found {invalid_ohlc.sum()} invalid OHLC relationships in {symbol}")
        
        # Check for negative values
        negative_values = (df[required_cols] < 0).any()
        if negative_values.any():
            logger.warning(f"Found negative values in {symbol}: {negative_values[negative_values].index.tolist()}")
    
    def load_multiple_symbols(self, symbols: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Load data for multiple symbols.
        
        Args:
            symbols: List of symbol names to load
            
        Returns:
            Dictionary mapping symbol names to DataFrames
        """
        result = {}
        failed_symbols = []
        
        for symbol in symbols:
            try:
                result[symbol.upper()] = self.load_symbol_data(symbol)
            except Exception as e:
                logger.error(f"Failed to load {symbol}: {e}")
                failed_symbols.append(symbol)
        
        if failed_symbols:
            logger.warning(f"Failed to load {len(failed_symbols)} symbols: {failed_symbols}")
        
        logger.info(f"Successfully loaded {len(result)} symbols")
        return result
    
    def get_symbol_info(self, symbol: str) -> Dict:
        """
        Get metadata information for a symbol.
        
        Args:
            symbol: Trading symbol name
            
        Returns:
            Dictionary containing symbol metadata
        """
        symbol_lower = symbol.lower()
        file_path = self.data_directory / f"{symbol_lower}_data.json"
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file for symbol {symbol} not found")
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Extract metadata (excluding klines_data)
            info = {k: v for k, v in data.items() if k != 'klines_data'}
            return info
            
        except Exception as e:
            raise ValueError(f"Error loading symbol info for {symbol}: {e}")
    
    def get_date_range(self, symbol: str) -> Tuple[datetime, datetime]:
        """
        Get the date range of available data for a symbol.
        
        Args:
            symbol: Trading symbol name
            
        Returns:
            Tuple of (start_date, end_date)
        """
        if symbol.upper() in self.symbol_data:
            df = self.symbol_data[symbol.upper()]
        else:
            df = self.load_symbol_data(symbol)
        
        return df.index.min().to_pydatetime(), df.index.max().to_pydatetime()
    
    def resample_data(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        """
        Resample OHLCV data to different timeframe.
        
        Args:
            df: DataFrame with OHLCV data
            timeframe: Target timeframe ('1H', '4H', '1D', '1W', etc.)
            
        Returns:
            Resampled DataFrame
        """
        if df.empty:
            return df
        
        # Define aggregation rules for OHLCV data
        agg_rules = {
            'open': 'first',
            'high': 'max',
            'low': 'min',
            'close': 'last',
            'volume': 'sum',
            'quote_volume': 'sum',
            'num_trades': 'sum',
            'taker_buy_volume': 'sum',
            'taker_buy_quote_volume': 'sum'
        }
        
        # Only aggregate columns that exist in the DataFrame
        available_agg_rules = {k: v for k, v in agg_rules.items() if k in df.columns}
        
        # Resample the data
        resampled = df.resample(timeframe).agg(available_agg_rules)
        
        # Forward fill any missing data and drop rows with no data
        resampled = resampled.fillna(method='ffill').dropna()
        
        # Copy other columns if they exist
        other_cols = [col for col in df.columns if col not in available_agg_rules]
        for col in other_cols:
            if col in df.columns:
                resampled[col] = df[col].resample(timeframe).first()
        
        return resampled
    
    def get_summary_statistics(self, symbol: str) -> Dict:
        """
        Get summary statistics for a symbol's data.
        
        Args:
            symbol: Trading symbol name
            
        Returns:
            Dictionary with summary statistics
        """
        if symbol.upper() in self.symbol_data:
            df = self.symbol_data[symbol.upper()]
        else:
            df = self.load_symbol_data(symbol)
        
        stats = {
            'symbol': symbol.upper(),
            'total_records': len(df),
            'date_range': {
                'start': df.index.min().strftime('%Y-%m-%d %H:%M:%S'),
                'end': df.index.max().strftime('%Y-%m-%d %H:%M:%S'),
                'days': (df.index.max() - df.index.min()).days
            },
            'price_stats': {
                'min_price': float(df['low'].min()),
                'max_price': float(df['high'].max()),
                'avg_close': float(df['close'].mean()),
                'current_price': float(df['close'].iloc[-1])
            },
            'volume_stats': {
                'total_volume': float(df['volume'].sum()),
                'avg_volume': float(df['volume'].mean()),
                'max_volume': float(df['volume'].max())
            },
            'data_quality': {
                'missing_values': df.isnull().sum().to_dict(),
                'duplicate_timestamps': df.index.duplicated().sum()
            }
        }
        
        return stats