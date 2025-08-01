#!/usr/bin/env python3
"""
Price Chart Visualization Module

Creates terminal-based price charts for cryptocurrency data using plotext.
"""

import plotext as plt
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
import logging
from io import StringIO
import sys


class PriceChartGenerator:
    """Generates terminal-based price charts for cryptocurrency data."""
    
    def __init__(self):
        """Initialize the chart generator."""
        self.logger = self._setup_logger()
        
        # Color scheme for different symbols
        self.colors = [
            'bright blue', 'bright red', 'bright green', 'bright yellow', 
            'bright magenta', 'bright cyan', 'blue', 'red', 'green', 'yellow'
        ]
    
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
    
    def create_price_chart(self, multi_data: Dict[str, pd.DataFrame], 
                          title: str = "Price Chart", 
                          width: int = 80, 
                          height: int = 20,
                          normalize: bool = False) -> str:
        """
        Create a price chart for multiple symbols.
        
        Args:
            multi_data: Dictionary mapping symbols to their DataFrames
            title: Chart title
            width: Chart width in characters
            height: Chart height in characters
            normalize: Whether to normalize prices (start at 100)
            
        Returns:
            String representation of the chart
        """
        if not multi_data:
            return "No data available for chart"
        
        try:
            # Clear previous plots
            plt.clear_figure()
            
            # Set plot size
            plt.plot_size(width, height)
            
            # Find the common date range across all symbols
            all_start_dates = []
            all_end_dates = []
            
            for symbol, df in multi_data.items():
                if df is not None and len(df) > 0:
                    all_start_dates.append(df.index[0])
                    all_end_dates.append(df.index[-1])
            
            if not all_start_dates:
                return "No valid data to plot"
            
            # Use the latest start date and earliest end date for common range
            common_start = max(all_start_dates)
            common_end = min(all_end_dates)
            
            # Plot each symbol
            symbol_count = 0
            
            for symbol, df in multi_data.items():
                if df is None or len(df) == 0:
                    continue
                
                # Filter to common date range
                df_filtered = df[(df.index >= common_start) & (df.index <= common_end)]
                if len(df_filtered) == 0:
                    continue
                
                # Prepare data
                dates = df_filtered.index
                prices = df_filtered['close'].values
                
                if normalize:
                    # Normalize to start at 100
                    first_price = prices[0]
                    prices = (prices / first_price) * 100
                
                # Convert dates to numerical values using common start date
                date_nums = [(date - common_start).days for date in dates]
                
                # Select color
                color = self.colors[symbol_count % len(self.colors)]
                
                # Plot line
                plt.plot(date_nums, prices, label=symbol, color=color)
                symbol_count += 1
            
            # Configure plot
            symbol_list = ", ".join(multi_data.keys())
            full_title = f"{title} - {symbol_list}"
            plt.title(full_title)
            plt.xlabel("Days")
            
            if normalize:
                plt.ylabel("Normalized Price (Base: 100)")
            else:
                plt.ylabel("Price (USD)")
            
            # Format date labels on x-axis (simplified for plotext 5.x)
            if symbol_count > 0:
                # Add date range using the common dates
                date_range = f" ({common_start.strftime('%m/%d')} - {common_end.strftime('%m/%d')})"
                plt.title(full_title + date_range)
            
            # Capture plot as string
            old_stdout = sys.stdout
            sys.stdout = buffer = StringIO()
            
            plt.show()
            
            sys.stdout = old_stdout
            chart_string = buffer.getvalue()
            
            return chart_string
            
        except Exception as e:
            self.logger.error(f"Error creating price chart: {e}")
            return f"Error creating chart: {e}"
    
    def create_volume_chart(self, multi_data: Dict[str, pd.DataFrame],
                           title: str = "Volume Chart",
                           width: int = 80,
                           height: int = 15) -> str:
        """
        Create a volume chart for multiple symbols.
        
        Args:
            multi_data: Dictionary mapping symbols to their DataFrames
            title: Chart title
            width: Chart width in characters
            height: Chart height in characters
            
        Returns:
            String representation of the volume chart
        """
        if not multi_data:
            return "No data available for volume chart"
        
        try:
            # Clear previous plots
            plt.clear_figure()
            
            # Set plot size
            plt.plot_size(width, height)
            
            # Find the common date range across all symbols
            all_start_dates = []
            all_end_dates = []
            
            for symbol, df in multi_data.items():
                if df is not None and len(df) > 0 and 'volume' in df.columns:
                    all_start_dates.append(df.index[0])
                    all_end_dates.append(df.index[-1])
            
            if not all_start_dates:
                return "No valid volume data to plot"
            
            # Use the latest start date and earliest end date for common range
            common_start = max(all_start_dates)
            common_end = min(all_end_dates)
            
            # Plot each symbol's volume
            symbol_count = 0
            
            for symbol, df in multi_data.items():
                if df is None or len(df) == 0 or 'volume' not in df.columns:
                    continue
                
                # Filter to common date range
                df_filtered = df[(df.index >= common_start) & (df.index <= common_end)]
                if len(df_filtered) == 0:
                    continue
                
                # Prepare data
                dates = df_filtered.index
                volumes = df_filtered['volume'].values
                
                # Convert dates to numerical values using common start date
                date_nums = [(date - common_start).days for date in dates]
                
                # Select color
                color = self.colors[symbol_count % len(self.colors)]
                
                # Plot volume as bars or lines
                plt.plot(date_nums, volumes, label=symbol, color=color)
                symbol_count += 1
            
            # Configure plot
            symbol_list = ", ".join(multi_data.keys())
            full_title = f"{title} - {symbol_list}"
            plt.title(full_title)
            plt.xlabel("Days")
            plt.ylabel("Volume")
            
            # Add date range to title for plotext 5.x
            if symbol_count > 0:
                # Add date range using the common dates
                date_range = f" ({common_start.strftime('%m/%d')} - {common_end.strftime('%m/%d')})"
                plt.title(full_title + date_range)
            
            # Capture plot as string
            old_stdout = sys.stdout
            sys.stdout = buffer = StringIO()
            
            plt.show()
            
            sys.stdout = old_stdout
            chart_string = buffer.getvalue()
            
            return chart_string
            
        except Exception as e:
            self.logger.error(f"Error creating volume chart: {e}")
            return f"Error creating volume chart: {e}"
    
    def create_comparison_chart(self, multi_data: Dict[str, pd.DataFrame],
                               chart_type: str = "both",
                               width: int = 100, 
                               height: int = 25) -> str:
        """
        Create a comprehensive comparison chart with prices and optionally volume.
        
        Args:
            multi_data: Dictionary mapping symbols to their DataFrames
            chart_type: "price", "volume", or "both"
            width: Chart width in characters
            height: Chart height in characters
            
        Returns:
            String representation of the comparison chart
        """
        if not multi_data:
            return "No data available for comparison chart"
        
        try:
            result = ""
            
            if chart_type in ["price", "both"]:
                # Create normalized price chart
                price_chart = self.create_price_chart(
                    multi_data, 
                    title=f"Price Comparison - {len(multi_data)} Symbols (Normalized to 100)",
                    width=width,
                    height=height//2 if chart_type == "both" else height,
                    normalize=True
                )
                result += price_chart + "\n"
            
            if chart_type in ["volume", "both"]:
                # Create volume chart
                volume_chart = self.create_volume_chart(
                    multi_data,
                    title=f"Volume Comparison - {len(multi_data)} Symbols",
                    width=width,
                    height=height//2 if chart_type == "both" else height
                )
                result += volume_chart
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error creating comparison chart: {e}")
            return f"Error creating comparison chart: {e}"
    
    def create_mini_sparkline(self, prices: List[float], width: int = 20) -> str:
        """
        Create a mini sparkline chart for a price series.
        
        Args:
            prices: List of price values
            width: Width of the sparkline in characters
            
        Returns:
            String representation of the sparkline
        """
        if not prices or len(prices) < 2:
            return "─" * width
        
        try:
            # Normalize prices to 0-7 range for block characters
            min_price = min(prices)
            max_price = max(prices)
            
            if max_price == min_price:
                return "─" * width
            
            price_range = max_price - min_price
            
            # Create sparkline using block characters
            sparkline_chars = " ▁▂▃▄▅▆▇█"
            sparkline = ""
            
            # Sample prices to fit width
            if len(prices) > width:
                step = len(prices) / width
                sampled_prices = [prices[int(i * step)] for i in range(width)]
            else:
                sampled_prices = prices
                # Pad if necessary
                while len(sampled_prices) < width:
                    sampled_prices.append(sampled_prices[-1])
            
            for price in sampled_prices:
                normalized = (price - min_price) / price_range
                char_index = int(normalized * 8)
                char_index = min(char_index, 8)  # Ensure within bounds
                sparkline += sparkline_chars[char_index]
            
            return sparkline
            
        except Exception as e:
            self.logger.error(f"Error creating sparkline: {e}")
            return "─" * width
    
    def create_performance_summary(self, multi_data: Dict[str, pd.DataFrame]) -> str:
        """
        Create a text-based performance summary with mini charts.
        
        Args:
            multi_data: Dictionary mapping symbols to their DataFrames
            
        Returns:
            String representation of the performance summary
        """
        if not multi_data:
            return "No data available for performance summary"
        
        try:
            summary = "PRICE PERFORMANCE SUMMARY\n"
            summary += "=" * 60 + "\n\n"
            
            for symbol, df in multi_data.items():
                if df is None or len(df) == 0:
                    continue
                
                prices = df['close'].values
                first_price = prices[0]
                last_price = prices[-1]
                
                # Calculate performance
                total_return = ((last_price / first_price) - 1) * 100
                
                # Create mini sparkline
                sparkline = self.create_mini_sparkline(prices.tolist(), 30)
                
                # Format summary line
                summary += f"{symbol:<12} {sparkline} {total_return:+7.2f}%\n"
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Error creating performance summary: {e}")
            return f"Error creating performance summary: {e}"