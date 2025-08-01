#!/usr/bin/env python3
"""
Data Loading and Processing Module for Crypto Dashboard

Handles loading, processing, and preparing cryptocurrency data for visualization.
"""

import json
import csv
import os
import pandas as pd
import numpy as np
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging
from pathlib import Path


class CryptoDataLoader:
    """Loads and processes cryptocurrency data for dashboard visualization."""
    
    def __init__(self, data_directory: str = "binance_historical_data"):
        """
        Initialize the data loader.
        
        Args:
            data_directory: Directory containing downloaded crypto data
        """
        self.data_dir = Path(data_directory)
        self.json_dir = self.data_dir / "json"
        self.csv_dir = self.data_dir / "csv"
        self.logger = self._setup_logger()
        
        # Cache for loaded data
        self._symbol_cache = {}
        self._summary_cache = None
        self._market_overview_cache = None
        
        self.logger.info(f"Initialized CryptoDataLoader with data directory: {data_directory}")
    
    def _setup_logger(self) -> logging.Logger:
        """Set up logging configuration."""
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            ch = logging.StreamHandler()
            ch.setLevel(logging.INFO)
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            ch.setFormatter(formatter)
            logger.addHandler(ch)
        
        return logger
    
    def get_download_summary(self) -> Optional[Dict[str, Any]]:
        """Load the download summary containing metadata about available symbols."""
        if self._summary_cache is not None:
            return self._summary_cache
        
        summary_file = self.json_dir / "download_summary.json"
        
        if not summary_file.exists():
            self.logger.error(f"Download summary not found: {summary_file}")
            return None
        
        try:
            with open(summary_file, 'r') as f:
                self._summary_cache = json.load(f)
            
            self.logger.info(f"Loaded download summary: {self._summary_cache['successful_downloads']} symbols")
            return self._summary_cache
            
        except Exception as e:
            self.logger.error(f"Error loading download summary: {e}")
            return None
    
    def get_available_symbols(self) -> List[str]:
        """Get list of successfully downloaded symbols."""
        summary = self.get_download_summary()
        if summary:
            return summary.get('successful_symbols', [])
        return []
    
    def load_symbol_data(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Load complete data for a specific symbol.
        
        Args:
            symbol: Trading symbol (e.g., 'BTCUSDT')
            
        Returns:
            Complete symbol data or None if not found
        """
        if symbol in self._symbol_cache:
            return self._symbol_cache[symbol]
        
        json_file = self.json_dir / f"{symbol.lower()}_data.json"
        
        if not json_file.exists():
            self.logger.warning(f"Data file not found for {symbol}: {json_file}")
            return None
        
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Cache the data
            self._symbol_cache[symbol] = data
            
            self.logger.debug(f"Loaded data for {symbol}: {data['total_records']} records")
            return data
            
        except Exception as e:
            self.logger.error(f"Error loading data for {symbol}: {e}")
            return None
    
    def load_symbol_dataframe(self, symbol: str) -> Optional[pd.DataFrame]:
        """
        Load symbol data as a pandas DataFrame.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            DataFrame with OHLCV data or None if not found
        """
        csv_file = self.csv_dir / f"{symbol.lower()}_klines.csv"
        
        if not csv_file.exists():
            self.logger.warning(f"CSV file not found for {symbol}: {csv_file}")
            return None
        
        try:
            df = pd.read_csv(csv_file)
            
            # Convert timestamp to datetime
            df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms', utc=True)
            df.set_index('datetime', inplace=True)
            
            # Ensure numeric columns are properly typed
            numeric_columns = ['open', 'high', 'low', 'close', 'volume', 'quote_asset_volume']
            for col in numeric_columns:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            self.logger.debug(f"Loaded DataFrame for {symbol}: {len(df)} rows")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading DataFrame for {symbol}: {e}")
            return None
    
    def get_market_overview(self) -> Dict[str, Any]:
        """
        Generate market overview with key statistics.
        
        Returns:
            Market overview data
        """
        if self._market_overview_cache is not None:
            return self._market_overview_cache
        
        symbols = self.get_available_symbols()
        
        if not symbols:
            return {}
        
        overview = {
            'total_symbols': len(symbols),
            'market_data': [],
            'top_gainers': [],
            'top_losers': [],
            'highest_volume': [],
            'updated_at': datetime.now().isoformat()
        }
        
        # Collect data for all symbols
        for symbol in symbols[:50]:  # Limit to first 50 for performance
            data = self.load_symbol_data(symbol)
            if data:
                overview['market_data'].append({
                    'symbol': symbol,
                    'base_asset': data.get('base_asset', ''),
                    'current_price': data.get('current_price', 0),
                    'price_change_24h': data.get('price_change_24h', 0),
                    'price_change_percent_24h': data.get('price_change_percent_24h', 0),
                    'volume_24h': data.get('volume_24h', 0),
                    'quote_volume_24h': data.get('quote_volume_24h', 0),
                    'total_records': data.get('total_records', 0)
                })
        
        # Sort and get top performers
        market_data = overview['market_data']
        
        # Top gainers (by percentage)
        overview['top_gainers'] = sorted(
            market_data, 
            key=lambda x: x['price_change_percent_24h'], 
            reverse=True
        )[:10]
        
        # Top losers (by percentage)
        overview['top_losers'] = sorted(
            market_data, 
            key=lambda x: x['price_change_percent_24h']
        )[:10]
        
        # Highest volume
        overview['highest_volume'] = sorted(
            market_data, 
            key=lambda x: x['quote_volume_24h'], 
            reverse=True
        )[:10]
        
        self._market_overview_cache = overview
        self.logger.info(f"Generated market overview for {len(market_data)} symbols")
        
        return overview
    
    def get_symbol_statistics(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Calculate comprehensive statistics for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Symbol statistics or None if data not available
        """
        df = self.load_symbol_dataframe(symbol)
        data = self.load_symbol_data(symbol)
        
        if df is None or data is None:
            return None
        
        try:
            # Basic statistics
            stats = {
                'symbol': symbol,
                'base_asset': data.get('base_asset', ''),
                'total_records': len(df),
                'data_range': {
                    'first_date': df.index[0].isoformat() if len(df) > 0 else None,
                    'last_date': df.index[-1].isoformat() if len(df) > 0 else None,
                    'days': len(df)
                },
                'current_price': data.get('current_price', 0),
                'price_24h_change': data.get('price_change_24h', 0),
                'price_24h_change_percent': data.get('price_change_percent_24h', 0)
            }
            
            if len(df) > 0:
                # Price statistics
                stats['price_stats'] = {
                    'all_time_high': float(df['high'].max()),
                    'all_time_low': float(df['low'].min()),
                    'average_price': float(df['close'].mean()),
                    'median_price': float(df['close'].median()),
                    'price_volatility': float(df['close'].pct_change().std() * 100)
                }
                
                # Volume statistics
                stats['volume_stats'] = {
                    'average_volume': float(df['volume'].mean()),
                    'max_volume': float(df['volume'].max()),
                    'current_volume_24h': data.get('volume_24h', 0),
                    'current_quote_volume_24h': data.get('quote_volume_24h', 0)
                }
                
                # Recent performance (last 30 days if available)
                recent_df = df.tail(30)
                if len(recent_df) > 1:
                    stats['recent_performance'] = {
                        'return_30d': float(((recent_df['close'].iloc[-1] / recent_df['close'].iloc[0]) - 1) * 100),
                        'max_30d': float(recent_df['high'].max()),
                        'min_30d': float(recent_df['low'].min()),
                        'avg_volume_30d': float(recent_df['volume'].mean())
                    }
            
            return stats
            
        except Exception as e:
            self.logger.error(f"Error calculating statistics for {symbol}: {e}")
            return None
    
    def get_price_data_for_chart(self, symbol: str, days: Optional[int] = None) -> Optional[pd.DataFrame]:
        """
        Get price data formatted for charting.
        
        Args:
            symbol: Trading symbol
            days: Number of recent days to include (None for all data)
            
        Returns:
            DataFrame suitable for price charting
        """
        df = self.load_symbol_dataframe(symbol)
        
        if df is None:
            return None
        
        if days is not None and days > 0:
            df = df.tail(days)
        
        # Return only essential columns for charting
        chart_columns = ['open', 'high', 'low', 'close', 'volume']
        return df[chart_columns].copy()
    
    def search_symbols(self, query: str) -> List[Dict[str, Any]]:
        """
        Search for symbols matching the query.
        
        Args:
            query: Search query (symbol or base asset name)
            
        Returns:
            List of matching symbols with basic info
        """
        available_symbols = self.get_available_symbols()
        query_upper = query.upper()
        
        matches = []
        
        for symbol in available_symbols:
            # Check if query matches symbol or base asset
            base_asset = symbol.replace('USDT', '')
            
            if (query_upper in symbol or 
                query_upper in base_asset or 
                symbol.startswith(query_upper) or 
                base_asset.startswith(query_upper)):
                
                data = self.load_symbol_data(symbol)
                if data:
                    matches.append({
                        'symbol': symbol,
                        'base_asset': data.get('base_asset', base_asset),
                        'current_price': data.get('current_price', 0),
                        'price_change_percent_24h': data.get('price_change_percent_24h', 0),
                        'volume_24h': data.get('quote_volume_24h', 0)
                    })
        
        # Sort by relevance (exact matches first, then by volume)
        matches.sort(key=lambda x: (
            0 if x['symbol'] == query_upper else 1,  # Exact symbol match first
            -x['volume_24h']  # Then by volume (descending)
        ))
        
        return matches
    
    def get_correlation_matrix(self, symbols: List[str], days: int = 30) -> Optional[pd.DataFrame]:
        """
        Calculate price correlation matrix for given symbols.
        
        Args:
            symbols: List of symbols to analyze
            days: Number of recent days to analyze
            
        Returns:
            Correlation matrix DataFrame
        """
        price_data = {}
        
        for symbol in symbols:
            df = self.load_symbol_dataframe(symbol)
            if df is not None and len(df) > days:
                recent_prices = df['close'].tail(days)
                price_data[symbol] = recent_prices
        
        if len(price_data) < 2:
            return None
        
        # Create DataFrame with aligned data
        price_df = pd.DataFrame(price_data)
        
        # Calculate correlation matrix
        correlation_matrix = price_df.corr()
        
        return correlation_matrix
    
    def get_historical_data_range(self, symbol: str) -> Optional[Dict[str, Any]]:
        """
        Get the data range information for a symbol.
        
        Args:
            symbol: Trading symbol
            
        Returns:
            Data range information or None if not available
        """
        df = self.load_symbol_dataframe(symbol)
        
        if df is None or len(df) == 0:
            return None
        
        try:
            first_date = df.index[0]
            last_date = df.index[-1]
            total_days = (last_date - first_date).days
            
            return {
                'symbol': symbol,
                'first_date': first_date,
                'last_date': last_date,
                'total_days': total_days,
                'total_records': len(df),
                'data_completeness': len(df) / (total_days + 1) if total_days > 0 else 1.0
            }
            
        except Exception as e:
            self.logger.error(f"Error getting data range for {symbol}: {e}")
            return None
    
    def get_historical_data_slice(self, symbol: str, start_date: Optional[datetime] = None, 
                                 end_date: Optional[datetime] = None, 
                                 limit: Optional[int] = None) -> Optional[pd.DataFrame]:
        """
        Get a slice of historical data for a symbol within date range.
        
        Args:
            symbol: Trading symbol
            start_date: Start date (None for earliest available)
            end_date: End date (None for latest available)
            limit: Maximum number of records to return
            
        Returns:
            Filtered DataFrame or None if not available
        """
        df = self.load_symbol_dataframe(symbol)
        
        if df is None or len(df) == 0:
            return None
        
        try:
            # Apply date filters
            if start_date is not None:
                if start_date.tzinfo is None:
                    start_date = start_date.replace(tzinfo=timezone.utc)
                df = df[df.index >= start_date]
            
            if end_date is not None:
                if end_date.tzinfo is None:
                    end_date = end_date.replace(tzinfo=timezone.utc)
                df = df[df.index <= end_date]
            
            # Apply limit
            if limit is not None and limit > 0:
                df = df.tail(limit)  # Get most recent records
            
            return df
            
        except Exception as e:
            self.logger.error(f"Error getting data slice for {symbol}: {e}")
            return None
    
    def get_price_movements(self, symbol: str, days: int = 30) -> Optional[Dict[str, Any]]:
        """
        Analyze price movements for a symbol over specified period.
        
        Args:
            symbol: Trading symbol
            days: Number of recent days to analyze
            
        Returns:
            Price movement analysis or None if not available
        """
        df = self.load_symbol_dataframe(symbol)
        
        if df is None or len(df) < days:
            return None
        
        try:
            recent_df = df.tail(days)
            
            # Calculate daily returns
            daily_returns = recent_df['close'].pct_change().dropna()
            
            # Price movement statistics
            movements = {
                'symbol': symbol,
                'period_days': days,
                'start_price': float(recent_df['close'].iloc[0]),
                'end_price': float(recent_df['close'].iloc[-1]),
                'total_return': float(((recent_df['close'].iloc[-1] / recent_df['close'].iloc[0]) - 1) * 100),
                'volatility': float(daily_returns.std() * 100),
                'max_gain_day': float(daily_returns.max() * 100),
                'max_loss_day': float(daily_returns.min() * 100),
                'positive_days': int((daily_returns > 0).sum()),
                'negative_days': int((daily_returns < 0).sum()),
                'avg_daily_return': float(daily_returns.mean() * 100),
                'price_range': {
                    'high': float(recent_df['high'].max()),
                    'low': float(recent_df['low'].min()),
                    'range_percent': float(((recent_df['high'].max() / recent_df['low'].min()) - 1) * 100)
                }
            }
            
            return movements
            
        except Exception as e:
            self.logger.error(f"Error analyzing price movements for {symbol}: {e}")
            return None
    
    def get_volume_analysis(self, symbol: str, days: int = 30) -> Optional[Dict[str, Any]]:
        """
        Analyze trading volume patterns for a symbol.
        
        Args:
            symbol: Trading symbol
            days: Number of recent days to analyze
            
        Returns:
            Volume analysis or None if not available
        """
        df = self.load_symbol_dataframe(symbol)
        
        if df is None or len(df) < days:
            return None
        
        try:
            recent_df = df.tail(days)
            
            volume_analysis = {
                'symbol': symbol,
                'period_days': days,
                'avg_volume': float(recent_df['volume'].mean()),
                'max_volume': float(recent_df['volume'].max()),
                'min_volume': float(recent_df['volume'].min()),
                'avg_quote_volume': float(recent_df['quote_asset_volume'].mean()),
                'volume_trend': 'increasing' if recent_df['volume'].iloc[-1] > recent_df['volume'].mean() else 'decreasing',
                'high_volume_days': int((recent_df['volume'] > recent_df['volume'].quantile(0.75)).sum()),
                'low_volume_days': int((recent_df['volume'] < recent_df['volume'].quantile(0.25)).sum())
            }
            
            return volume_analysis
            
        except Exception as e:
            self.logger.error(f"Error analyzing volume for {symbol}: {e}")
            return None
    
    def get_ohlc_summary(self, symbol: str, period: str = '1M') -> Optional[List[Dict[str, Any]]]:
        """
        Get OHLC summary data aggregated by period.
        
        Args:
            symbol: Trading symbol
            period: Aggregation period ('1W', '1M', '3M', '1Y')
            
        Returns:
            List of OHLC summaries or None if not available
        """
        df = self.load_symbol_dataframe(symbol)
        
        if df is None or len(df) == 0:
            return None
        
        try:
            # Group by period
            if period == '1W':
                grouped = df.groupby(pd.Grouper(freq='W'))
            elif period == '1M':
                grouped = df.groupby(pd.Grouper(freq='M'))
            elif period == '3M':
                grouped = df.groupby(pd.Grouper(freq='3M'))
            elif period == '1Y':
                grouped = df.groupby(pd.Grouper(freq='Y'))
            else:
                grouped = df.groupby(pd.Grouper(freq='M'))  # Default to monthly
            
            summaries = []
            
            for period_start, group in grouped:
                if len(group) == 0:
                    continue
                
                summary = {
                    'period_start': period_start.strftime('%Y-%m-%d'),
                    'period_end': group.index[-1].strftime('%Y-%m-%d'),
                    'open': float(group['open'].iloc[0]),
                    'high': float(group['high'].max()),
                    'low': float(group['low'].min()),
                    'close': float(group['close'].iloc[-1]),
                    'volume': float(group['volume'].sum()),
                    'avg_volume': float(group['volume'].mean()),
                    'days': len(group),
                    'return_percent': float(((group['close'].iloc[-1] / group['open'].iloc[0]) - 1) * 100)
                }
                
                summaries.append(summary)
            
            return summaries
            
        except Exception as e:
            self.logger.error(f"Error getting OHLC summary for {symbol}: {e}")
            return None
    
    def get_multi_symbol_comparison(self, symbols: List[str], days: int = 30) -> Optional[Dict[str, Any]]:
        """
        Compare multiple symbols over a specified period.
        
        Args:
            symbols: List of trading symbols to compare
            days: Number of recent days to analyze
            
        Returns:
            Comparison data for all symbols or None if not available
        """
        if not symbols:
            return None
        
        try:
            comparison_data = {
                'symbols': symbols,
                'period_days': days,
                'comparison_date': datetime.now().isoformat(),
                'symbol_data': {},
                'performance_ranking': [],
                'volatility_ranking': [],
                'volume_ranking': []
            }
            
            # Collect data for each symbol
            valid_symbols = []
            for symbol in symbols:
                movements = self.get_price_movements(symbol, days)
                volume_analysis = self.get_volume_analysis(symbol, days)
                
                if movements and volume_analysis:
                    symbol_info = {
                        'symbol': symbol,
                        'total_return': movements['total_return'],
                        'volatility': movements['volatility'],
                        'avg_daily_return': movements['avg_daily_return'],
                        'positive_days': movements['positive_days'],
                        'negative_days': movements['negative_days'],
                        'max_gain_day': movements['max_gain_day'],
                        'max_loss_day': movements['max_loss_day'],
                        'avg_volume': volume_analysis['avg_volume'],
                        'volume_trend': volume_analysis['volume_trend'],
                        'high_volume_days': volume_analysis['high_volume_days']
                    }
                    
                    comparison_data['symbol_data'][symbol] = symbol_info
                    valid_symbols.append(symbol)
            
            if not valid_symbols:
                return None
            
            # Create rankings
            symbol_data_list = list(comparison_data['symbol_data'].values())
            
            # Performance ranking (by total return)
            comparison_data['performance_ranking'] = sorted(
                symbol_data_list, 
                key=lambda x: x['total_return'], 
                reverse=True
            )
            
            # Volatility ranking (lowest to highest)
            comparison_data['volatility_ranking'] = sorted(
                symbol_data_list, 
                key=lambda x: x['volatility']
            )
            
            # Volume ranking (by average volume)
            comparison_data['volume_ranking'] = sorted(
                symbol_data_list, 
                key=lambda x: x['avg_volume'], 
                reverse=True
            )
            
            return comparison_data
            
        except Exception as e:
            self.logger.error(f"Error comparing symbols {symbols}: {e}")
            return None
    
    def get_multi_symbol_historical_data(self, symbols: List[str], start_date: Optional[datetime] = None,
                                       end_date: Optional[datetime] = None) -> Optional[Dict[str, pd.DataFrame]]:
        """
        Get historical data for multiple symbols in aligned format.
        
        Args:
            symbols: List of trading symbols
            start_date: Start date (None for earliest available)
            end_date: End date (None for latest available)
            
        Returns:
            Dictionary mapping symbols to their DataFrames
        """
        if not symbols:
            return None
        
        try:
            multi_data = {}
            
            for symbol in symbols:
                df = self.get_historical_data_slice(symbol, start_date, end_date, None)
                if df is not None and len(df) > 0:
                    # Only keep essential columns for comparison
                    essential_columns = ['open', 'high', 'low', 'close', 'volume']
                    available_columns = [col for col in essential_columns if col in df.columns]
                    multi_data[symbol] = df[available_columns].copy()
            
            return multi_data if multi_data else None
            
        except Exception as e:
            self.logger.error(f"Error getting multi-symbol data for {symbols}: {e}")
            return None
    
    def create_normalized_comparison(self, symbols: List[str], days: int = 30, 
                                   base_value: float = 100.0) -> Optional[pd.DataFrame]:
        """
        Create normalized price comparison starting from a base value.
        
        Args:
            symbols: List of trading symbols to compare
            days: Number of recent days to analyze
            base_value: Starting value for normalization (default 100)
            
        Returns:
            DataFrame with normalized prices for comparison
        """
        if not symbols:
            return None
        
        try:
            start_date = datetime.now() - timedelta(days=days)
            multi_data = self.get_multi_symbol_historical_data(symbols, start_date, None)
            
            if not multi_data:
                return None
            
            # Create normalized comparison DataFrame
            normalized_data = {}
            
            for symbol, df in multi_data.items():
                if len(df) > 0:
                    # Normalize to base value (percentage change from first price)
                    first_price = df['close'].iloc[0]
                    normalized_prices = (df['close'] / first_price) * base_value
                    normalized_data[symbol] = normalized_prices
            
            if normalized_data:
                comparison_df = pd.DataFrame(normalized_data)
                return comparison_df
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error creating normalized comparison for {symbols}: {e}")
            return None
    
    def validate_data_integrity(self) -> Dict[str, Any]:
        """
        Validate the integrity of loaded data.
        
        Returns:
            Validation report
        """
        report = {
            'summary_exists': self.get_download_summary() is not None,
            'total_symbols': 0,
            'valid_symbols': 0,
            'invalid_symbols': [],
            'missing_files': [],
            'data_issues': []
        }
        
        summary = self.get_download_summary()
        if summary:
            symbols = summary.get('successful_symbols', [])
            report['total_symbols'] = len(symbols)
            
            for symbol in symbols:
                # Check if files exist
                json_file = self.json_dir / f"{symbol.lower()}_data.json"
                csv_file = self.csv_dir / f"{symbol.lower()}_klines.csv"
                
                if not json_file.exists():
                    report['missing_files'].append(f"{symbol} JSON file")
                    continue
                
                if not csv_file.exists():
                    report['missing_files'].append(f"{symbol} CSV file")
                    continue
                
                # Try to load data
                try:
                    data = self.load_symbol_data(symbol)
                    df = self.load_symbol_dataframe(symbol)
                    
                    if data is None:
                        report['invalid_symbols'].append(symbol)
                        continue
                    
                    if df is None or len(df) == 0:
                        report['data_issues'].append(f"{symbol}: Empty or invalid DataFrame")
                        continue
                    
                    # Check data consistency
                    json_records = data.get('total_records', 0)
                    csv_records = len(df)
                    
                    if abs(json_records - csv_records) > 1:  # Allow small discrepancy
                        report['data_issues'].append(
                            f"{symbol}: Record count mismatch (JSON: {json_records}, CSV: {csv_records})"
                        )
                    
                    report['valid_symbols'] += 1
                    
                except Exception as e:
                    report['invalid_symbols'].append(symbol)
                    report['data_issues'].append(f"{symbol}: {str(e)}")
        
        self.logger.info(f"Data validation complete: {report['valid_symbols']}/{report['total_symbols']} valid symbols")
        
        return report