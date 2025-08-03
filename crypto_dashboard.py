#!/usr/bin/env python3
"""
Terminal-based Cryptocurrency Dashboard

A comprehensive dashboard for viewing cryptocurrency data using Textual.
"""

import asyncio
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from textual.app import App, ComposeResult
from textual.containers import Container, Vertical, Horizontal, ScrollableContainer
from textual.widgets import (
    Header, Footer, DataTable, Static, Button, Input, 
    TabbedContent, TabPane, Select, Label, ProgressBar, Log
)
from textual.reactive import reactive
from textual.message import Message
from textual import on, work
from textual.screen import ModalScreen
from textual.coordinate import Coordinate

from rich.console import Console
from rich.table import Table
from rich.text import Text
from rich.panel import Panel
from rich.progress import Progress

from data_loader import CryptoDataLoader
from price_charts import PriceChartGenerator
import pandas as pd
import numpy as np
import json
import asyncio
from pathlib import Path

# Import ML components (optional - gracefully handle missing dependencies)
ML_AVAILABLE = True
try:
    from crypto_algo_trading.ml_strategies.random_forest_strategy import RandomForestStrategy
    from crypto_algo_trading.ml_strategies.gradient_boosting_strategy import GradientBoostingStrategy
    from crypto_algo_trading.ml_strategies.lstm_strategy import LSTMStrategy
    from crypto_algo_trading.ml_strategies.dqn_strategy import DQNStrategy
    from crypto_algo_trading.ml_strategies.ensemble_meta_strategy import EnsembleMetaStrategy
    from crypto_algo_trading.ml_models import ModelManager, HyperparameterTuner
    from crypto_algo_trading.backtesting import BacktestEngine
except ImportError as e:
    print(f"Warning: ML components not available: {e}")
    print("ML Training tab will be disabled. Install scikit-learn, tensorflow, and other ML dependencies to enable.")
    ML_AVAILABLE = False
    
    # Create placeholder classes
    class MLPlaceholder:
        def __init__(self, *args, **kwargs):
            pass
    
    RandomForestStrategy = MLPlaceholder
    GradientBoostingStrategy = MLPlaceholder
    LSTMStrategy = MLPlaceholder
    DQNStrategy = MLPlaceholder
    EnsembleMetaStrategy = MLPlaceholder
    ModelManager = MLPlaceholder
    HyperparameterTuner = MLPlaceholder
    BacktestEngine = MLPlaceholder


class MarketOverviewTab(Static):
    """Widget displaying market overview and top performers."""
    
    def __init__(self, data_loader: CryptoDataLoader) -> None:
        super().__init__()
        self.data_loader = data_loader
        self.market_data = {}
    
    def compose(self) -> ComposeResult:
        with Vertical():
            yield Label("Market Overview", classes="section-title")
            yield Static(id="market-summary")
            
            with Horizontal():
                with Vertical():
                    yield Label("Top Gainers (24h)", classes="subsection-title")
                    yield DataTable(id="gainers-table")
                
                with Vertical():
                    yield Label("Top Losers (24h)", classes="subsection-title")
                    yield DataTable(id="losers-table")
            
            with Horizontal():
                with Vertical():
                    yield Label("Highest Volume (24h)", classes="subsection-title")
                    yield DataTable(id="volume-table")
                
                with Vertical():
                    yield Label("Market Statistics", classes="subsection-title")
                    yield Static(id="market-stats")
    
    def on_mount(self) -> None:
        """Initialize the market overview when mounted."""
        self.load_market_data()
    
    @work(exclusive=True)
    async def load_market_data(self) -> None:
        """Load and display market overview data."""
        try:
            # Show loading message
            self.query_one("#market-summary", Static).update("Loading market data...")
            
            # Load market overview (this might take a moment)
            self.market_data = await asyncio.to_thread(self.data_loader.get_market_overview)
            
            if not self.market_data:
                self.query_one("#market-summary", Static).update("No market data available")
                return
            
            # Update summary
            summary_text = f"""
Total Symbols: {self.market_data.get('total_symbols', 0)}
Data Updated: {self.market_data.get('updated_at', 'Unknown')}
Available Markets: {len(self.market_data.get('market_data', []))}
            """.strip()
            
            self.query_one("#market-summary", Static).update(summary_text)
            
            # Update tables
            self._update_gainers_table()
            self._update_losers_table()
            self._update_volume_table()
            self._update_market_stats()
            
        except Exception as e:
            self.query_one("#market-summary", Static).update(f"Error loading market data: {e}")
    
    def _update_gainers_table(self) -> None:
        """Update the top gainers table."""
        table = self.query_one("#gainers-table", DataTable)
        table.clear(columns=True)
        
        table.add_columns("Symbol", "Price", "Change %", "Volume")
        
        for gainer in self.market_data.get('top_gainers', [])[:10]:
            price_change = gainer.get('price_change_percent_24h', 0)
            volume = gainer.get('quote_volume_24h', 0)
            
            table.add_row(
                gainer.get('symbol', ''),
                f"${gainer.get('current_price', 0):,.2f}",
                f"+{price_change:.2f}%",
                f"${volume:,.0f}"
            )
    
    def _update_losers_table(self) -> None:
        """Update the top losers table."""
        table = self.query_one("#losers-table", DataTable)
        table.clear(columns=True)
        
        table.add_columns("Symbol", "Price", "Change %", "Volume")
        
        for loser in self.market_data.get('top_losers', [])[:10]:
            price_change = loser.get('price_change_percent_24h', 0)
            volume = loser.get('quote_volume_24h', 0)
            
            table.add_row(
                loser.get('symbol', ''),
                f"${loser.get('current_price', 0):,.2f}",
                f"{price_change:.2f}%",
                f"${volume:,.0f}"
            )
    
    def _update_volume_table(self) -> None:
        """Update the highest volume table."""
        table = self.query_one("#volume-table", DataTable)
        table.clear(columns=True)
        
        table.add_columns("Symbol", "Price", "Volume", "Change %")
        
        for vol_leader in self.market_data.get('highest_volume', [])[:10]:
            price_change = vol_leader.get('price_change_percent_24h', 0)
            volume = vol_leader.get('quote_volume_24h', 0)
            
            table.add_row(
                vol_leader.get('symbol', ''),
                f"${vol_leader.get('current_price', 0):,.2f}",
                f"${volume:,.0f}",
                f"{price_change:+.2f}%"
            )
    
    def _update_market_stats(self) -> None:
        """Update market statistics panel."""
        stats_widget = self.query_one("#market-stats", Static)
        
        market_data = self.market_data.get('market_data', [])
        if not market_data:
            stats_widget.update("No statistics available")
            return
        
        # Calculate market statistics
        total_volume = sum(item.get('quote_volume_24h', 0) for item in market_data)
        avg_change = sum(item.get('price_change_percent_24h', 0) for item in market_data) / len(market_data)
        positive_count = sum(1 for item in market_data if item.get('price_change_percent_24h', 0) > 0)
        
        stats_text = f"""
Total 24h Volume: ${total_volume:,.0f}
Average Change: {avg_change:+.2f}%
Gainers: {positive_count}/{len(market_data)}
Losers: {len(market_data) - positive_count}/{len(market_data)}
        """.strip()
        
        stats_widget.update(stats_text)


class SymbolDetailTab(Static):
    """Widget for displaying detailed information about a specific symbol."""
    
    def __init__(self, data_loader: CryptoDataLoader) -> None:
        super().__init__()
        self.data_loader = data_loader
        self.current_symbol = None
    
    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="symbol-selector"):
                yield Label("Symbol:", classes="label")
                yield Input(placeholder="Enter symbol (e.g., BTCUSDT)", id="symbol-input")
                yield Button("Load", id="load-symbol-btn", variant="primary")
            
            yield Static(id="symbol-info", classes="symbol-info")
            
            with Horizontal():
                with Vertical():
                    yield Label("Price Statistics", classes="subsection-title")
                    yield Static(id="price-stats")
                
                with Vertical():
                    yield Label("Volume Statistics", classes="subsection-title")
                    yield Static(id="volume-stats")
            
            with Vertical():
                yield Label("Recent Performance", classes="subsection-title")
                yield Static(id="recent-performance")
    
    @on(Button.Pressed, "#load-symbol-btn")
    async def on_load_symbol(self, event: Button.Pressed) -> None:
        """Handle symbol loading."""
        symbol_input = self.query_one("#symbol-input", Input)
        symbol = symbol_input.value.strip().upper()
        
        if not symbol:
            return
        
        # Add USDT suffix if not present
        if not symbol.endswith('USDT') and len(symbol) <= 10:
            symbol = f"{symbol}USDT"
        
        await self.load_symbol_details(symbol)
    
    @on(Input.Submitted, "#symbol-input")
    async def on_symbol_submitted(self, event: Input.Submitted) -> None:
        """Handle symbol input submission."""
        symbol = event.value.strip().upper()
        
        if not symbol:
            return
        
        # Add USDT suffix if not present
        if not symbol.endswith('USDT') and len(symbol) <= 10:
            symbol = f"{symbol}USDT"
        
        await self.load_symbol_details(symbol)
    
    @work(exclusive=True)
    async def load_symbol_details(self, symbol: str) -> None:
        """Load and display detailed symbol information."""
        try:
            self.current_symbol = symbol
            
            # Show loading message
            self.query_one("#symbol-info", Static).update(f"Loading data for {symbol}...")
            
            # Load symbol statistics
            stats = await asyncio.to_thread(self.data_loader.get_symbol_statistics, symbol)
            
            if not stats:
                self.query_one("#symbol-info", Static).update(f"No data found for {symbol}")
                self._clear_detail_sections()
                return
            
            # Update symbol info
            info_text = f"""
Symbol: {stats['symbol']}
Base Asset: {stats['base_asset']}
Current Price: ${stats['current_price']:,.2f}
24h Change: {stats['price_24h_change']:+.2f} ({stats['price_24h_change_percent']:+.2f}%)
Total Records: {stats['total_records']:,}
Data Range: {stats['data_range']['days']} days
            """.strip()
            
            self.query_one("#symbol-info", Static).update(info_text)
            
            # Update price statistics
            self._update_price_stats(stats.get('price_stats', {}))
            
            # Update volume statistics
            self._update_volume_stats(stats.get('volume_stats', {}))
            
            # Update recent performance
            self._update_recent_performance(stats.get('recent_performance', {}))
            
        except Exception as e:
            self.query_one("#symbol-info", Static).update(f"Error loading {symbol}: {e}")
            self._clear_detail_sections()
    
    def _update_price_stats(self, price_stats: Dict[str, Any]) -> None:
        """Update price statistics display."""
        stats_widget = self.query_one("#price-stats", Static)
        
        if not price_stats:
            stats_widget.update("No price statistics available")
            return
        
        stats_text = f"""
All-Time High: ${price_stats.get('all_time_high', 0):,.2f}
All-Time Low: ${price_stats.get('all_time_low', 0):,.2f}
Average Price: ${price_stats.get('average_price', 0):,.2f}
Median Price: ${price_stats.get('median_price', 0):,.2f}
Volatility: {price_stats.get('price_volatility', 0):.2f}%
        """.strip()
        
        stats_widget.update(stats_text)
    
    def _update_volume_stats(self, volume_stats: Dict[str, Any]) -> None:
        """Update volume statistics display."""
        stats_widget = self.query_one("#volume-stats", Static)
        
        if not volume_stats:
            stats_widget.update("No volume statistics available")
            return
        
        stats_text = f"""
Current 24h Volume: {volume_stats.get('current_volume_24h', 0):,.2f}
Current 24h Quote Volume: ${volume_stats.get('current_quote_volume_24h', 0):,.0f}
Average Volume: {volume_stats.get('average_volume', 0):,.2f}
Max Volume: {volume_stats.get('max_volume', 0):,.2f}
        """.strip()
        
        stats_widget.update(stats_text)
    
    def _update_recent_performance(self, recent_performance: Dict[str, Any]) -> None:
        """Update recent performance display."""
        performance_widget = self.query_one("#recent-performance", Static)
        
        if not recent_performance:
            performance_widget.update("No recent performance data available")
            return
        
        performance_text = f"""
30-Day Return: {recent_performance.get('return_30d', 0):+.2f}%
30-Day High: ${recent_performance.get('max_30d', 0):,.2f}
30-Day Low: ${recent_performance.get('min_30d', 0):,.2f}
30-Day Avg Volume: {recent_performance.get('avg_volume_30d', 0):,.2f}
        """.strip()
        
        performance_widget.update(performance_text)
    
    def _clear_detail_sections(self) -> None:
        """Clear all detail sections."""
        self.query_one("#price-stats", Static).update("")
        self.query_one("#volume-stats", Static).update("")
        self.query_one("#recent-performance", Static).update("")


class SearchTab(Static):
    """Widget for searching and filtering cryptocurrency data."""
    
    def __init__(self, data_loader: CryptoDataLoader) -> None:
        super().__init__()
        self.data_loader = data_loader
        self.search_results = []
    
    def compose(self) -> ComposeResult:
        with Vertical():
            with Horizontal(classes="search-bar"):
                yield Label("Search:", classes="label")
                yield Input(placeholder="Search symbols or coins...", id="search-input")
                yield Button("Search", id="search-btn", variant="primary")
            
            yield Label("Search Results", classes="section-title")
            yield DataTable(id="search-results-table")
    
    @on(Button.Pressed, "#search-btn")
    async def on_search(self, event: Button.Pressed) -> None:
        """Handle search button press."""
        search_input = self.query_one("#search-input", Input)
        query = search_input.value.strip()
        
        if not query:
            return
        
        await self.perform_search(query)
    
    @on(Input.Submitted, "#search-input")
    async def on_search_submitted(self, event: Input.Submitted) -> None:
        """Handle search input submission."""
        query = event.value.strip()
        
        if not query:
            return
        
        await self.perform_search(query)
    
    @work(exclusive=True)
    async def perform_search(self, query: str) -> None:
        """Perform search and update results."""
        try:
            # Show loading in table
            table = self.query_one("#search-results-table", DataTable)
            table.clear(columns=True)
            table.add_columns("Symbol", "Status")
            table.add_row("Searching...", f"Query: {query}")
            
            # Perform search
            self.search_results = await asyncio.to_thread(self.data_loader.search_symbols, query)
            
            # Update results table
            self._update_search_results()
            
        except Exception as e:
            table = self.query_one("#search-results-table", DataTable)
            table.clear(columns=True)
            table.add_columns("Error")
            table.add_row(f"Search error: {e}")
    
    def _update_search_results(self) -> None:
        """Update the search results table."""
        table = self.query_one("#search-results-table", DataTable)
        table.clear(columns=True)
        
        if not self.search_results:
            table.add_columns("Result")
            table.add_row("No results found")
            return
        
        table.add_columns("Symbol", "Base Asset", "Price", "24h Change %", "24h Volume")
        
        for result in self.search_results[:20]:  # Limit to 20 results
            table.add_row(
                result.get('symbol', ''),
                result.get('base_asset', ''),
                f"${result.get('current_price', 0):,.2f}",
                f"{result.get('price_change_percent_24h', 0):+.2f}%",
                f"${result.get('volume_24h', 0):,.0f}"
            )


class HistoricalDataTab(Static):
    """Widget for exploring historical data of multiple selected cryptocurrencies."""
    
    def __init__(self, data_loader: CryptoDataLoader) -> None:
        super().__init__()
        self.data_loader = data_loader
        self.chart_generator = PriceChartGenerator()
        self.selected_symbols = []
        self.available_symbols = []
        self.comparison_mode = False
    
    def compose(self) -> ComposeResult:
        with Vertical():
            # Multi-symbol selection interface
            with Horizontal(classes="symbol-selector"):
                yield Label("Add Symbol:", classes="label")
                yield Input(placeholder="Enter symbol (e.g., BTC, ETH, SOL)", id="symbol-input")
                yield Button("Add", id="add-symbol-btn", variant="primary")
                yield Button("Clear All", id="clear-symbols-btn", variant="warning")
            
            # Selected symbols display
            with Horizontal(classes="selected-symbols"):
                yield Label("Selected:", classes="label")
                yield Static(id="selected-symbols-display", classes="symbols-display")
                yield Button("Compare", id="compare-btn", variant="success")
            
            # Controls
            with Horizontal(classes="period-selector"):
                yield Label("Period:", classes="label")
                yield Select(
                    options=[
                        ("Last 7 Days", "7d"),
                        ("Last 30 Days", "30d"),
                        ("Last 90 Days", "90d"),
                        ("Last 1 Year", "1y"),
                        ("All Data", "all")
                    ],
                    value="30d",
                    id="period-select"
                )
                yield Label("View Mode:", classes="label")
                yield Select(
                    options=[
                        ("Price Chart", "chart"),
                        ("Individual Analysis", "individual"), 
                        ("Comparison Table", "comparison"),
                        ("Performance Rankings", "rankings")
                    ],
                    value="chart",
                    id="view-mode-select"
                )
            
            # Quick selection buttons
            with Horizontal(classes="quick-select"):
                yield Button("Top 5", id="quick-top5", variant="default")
                yield Button("Major Coins", id="quick-major", variant="default")
                yield Button("DeFi Tokens", id="quick-defi", variant="default")
                yield Button("Layer 1", id="quick-layer1", variant="default")
            
            # Status info
            yield Static(id="status-info", classes="info-panel")
            
            # Main content area (dynamic based on view mode)
            yield Static(id="main-content", classes="main-content-area")
    
    def on_mount(self) -> None:
        """Initialize the historical data tab on mount."""
        self.available_symbols = self.data_loader.get_available_symbols()[:50]  # Limit for performance
        self._update_status("Ready to select cryptocurrencies for analysis")
    
    @on(Button.Pressed, "#add-symbol-btn")
    def on_add_symbol(self, event: Button.Pressed) -> None:
        """Handle adding a symbol to selection."""
        symbol_input = self.query_one("#symbol-input", Input)
        symbol = symbol_input.value.strip().upper()
        
        if not symbol:
            return
        
        # Add USDT suffix if not present and it's a short symbol
        if not symbol.endswith('USDT') and len(symbol) <= 10:
            symbol = f"{symbol}USDT"
        
        self._add_symbol(symbol)
        symbol_input.value = ""  # Clear input
    
    @on(Input.Submitted, "#symbol-input")
    def on_symbol_submitted(self, event: Input.Submitted) -> None:
        """Handle symbol input submission."""
        symbol = event.value.strip().upper()
        
        if not symbol:
            return
        
        # Add USDT suffix if not present
        if not symbol.endswith('USDT') and len(symbol) <= 10:
            symbol = f"{symbol}USDT"
        
        self._add_symbol(symbol)
        event.input.value = ""  # Clear input
    
    @on(Button.Pressed, "#clear-symbols-btn")
    def on_clear_symbols(self, event: Button.Pressed) -> None:
        """Handle clearing all selected symbols."""
        self.selected_symbols = []
        self._update_selected_symbols_display()
        self._update_status("All symbols cleared")
        self._clear_main_content()
    
    @on(Button.Pressed, "#compare-btn")
    def on_compare(self, event: Button.Pressed) -> None:
        """Handle comparison of selected symbols."""
        if len(self.selected_symbols) < 1:
            self._update_status("Please select at least one symbol to analyze")
            return
        
        self._load_and_display_data()
    
    @on(Select.Changed, "#period-select")
    def on_period_changed(self, event: Select.Changed) -> None:
        """Handle period selection change."""
        if self.selected_symbols:
            self._load_and_display_data()
    
    @on(Select.Changed, "#view-mode-select")
    def on_view_mode_changed(self, event: Select.Changed) -> None:
        """Handle view mode selection change."""
        if self.selected_symbols:
            self._load_and_display_data()
    
    # Quick selection buttons
    @on(Button.Pressed, "#quick-top5")
    def on_quick_top5(self, event: Button.Pressed) -> None:
        """Select top 5 cryptocurrencies by market cap."""
        top_symbols = ["BTCUSDT", "ETHUSDT", "USDCUSDT", "SOLUSDT", "XRPUSDT"]
        self._quick_select_sync(top_symbols, "Top 5 cryptocurrencies")
    
    @on(Button.Pressed, "#quick-major")
    def on_quick_major(self, event: Button.Pressed) -> None:
        """Select major cryptocurrencies."""
        major_symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT", "DOTUSDT", "LINKUSDT", "LTCUSDT"]
        self._quick_select_sync(major_symbols, "Major cryptocurrencies")
    
    @on(Button.Pressed, "#quick-defi")
    def on_quick_defi(self, event: Button.Pressed) -> None:
        """Select DeFi tokens."""
        defi_symbols = ["UNIUSDT", "AAVEUSDT", "COMPUSDT", "MKRUSDT", "SUSHIUSDT"]
        self._quick_select_sync(defi_symbols, "DeFi tokens")
    
    @on(Button.Pressed, "#quick-layer1")
    def on_quick_layer1(self, event: Button.Pressed) -> None:
        """Select Layer 1 blockchains."""
        layer1_symbols = ["ETHUSDT", "SOLUSDT", "ADAUSDT", "AVAXUSDT", "DOTUSDT", "ATOMUSDT"]
        self._quick_select_sync(layer1_symbols, "Layer 1 blockchains")
    
    def _add_symbol(self, symbol: str) -> None:
        """Add a symbol to the selected list."""
        if symbol in self.selected_symbols:
            self._update_status(f"{symbol} is already selected")
            return
        
        if symbol not in self.available_symbols:
            self._update_status(f"{symbol} not found in available data")
            return
        
        if len(self.selected_symbols) >= 10:
            self._update_status("Maximum 10 symbols allowed for comparison")
            return
        
        self.selected_symbols.append(symbol)
        self._update_selected_symbols_display()
        self._update_status(f"Added {symbol} to selection ({len(self.selected_symbols)}/10)")
    
    def _quick_select_sync(self, symbols: List[str], description: str) -> None:
        """Quick select a predefined set of symbols (synchronous version)."""
        # Filter only available symbols
        available_symbols = [s for s in symbols if s in self.available_symbols]
        
        if not available_symbols:
            self._update_status(f"None of the {description.lower()} are available in the dataset")
            return
        
        # Limit to 10 total symbols
        remaining_slots = 10 - len(self.selected_symbols)
        symbols_to_add = available_symbols[:remaining_slots]
        
        # Add only new symbols
        new_symbols = [s for s in symbols_to_add if s not in self.selected_symbols]
        self.selected_symbols.extend(new_symbols)
        
        self._update_selected_symbols_display()
        self._update_status(f"Selected {description}: {len(new_symbols)} symbols added")
    
    def _update_selected_symbols_display(self) -> None:
        """Update the display of selected symbols."""
        display = self.query_one("#selected-symbols-display", Static)
        
        if not self.selected_symbols:
            display.update("None selected")
            return
        
        # Show symbols with remove option (simulate clickable)
        symbols_text = " | ".join([f"{symbol}" for symbol in self.selected_symbols])
        display.update(f"{symbols_text} ({len(self.selected_symbols)}/10)")
    
    def _update_status(self, message: str) -> None:
        """Update status information."""
        status = self.query_one("#status-info", Static)
        status.update(message)
    
    def _clear_main_content(self) -> None:
        """Clear the main content area."""
        content = self.query_one("#main-content", Static)
        content.update("")
    
    @work(exclusive=True)
    async def _load_and_display_data(self) -> None:
        """Load and display data based on current selections and settings."""
        if not self.selected_symbols:
            return
        
        try:
            self._update_status("Loading data...")
            
            # Get current settings
            period_select = self.query_one("#period-select", Select)
            view_mode_select = self.query_one("#view-mode-select", Select)
            
            period = period_select.value
            view_mode = view_mode_select.value
            
            # Calculate analysis days
            analysis_days = self._get_analysis_days(period)
            
            # Load data based on view mode
            if view_mode == "chart":
                await self._show_price_chart(analysis_days)
            elif view_mode == "individual":
                await self._show_individual_analysis(analysis_days)
            elif view_mode == "comparison":
                await self._show_comparison_table(analysis_days)
            elif view_mode == "rankings":
                await self._show_performance_rankings(analysis_days)
            
            self._update_status(f"Analysis complete for {len(self.selected_symbols)} symbols ({period})")
            
        except Exception as e:
            self._update_status(f"Error loading data: {e}")
    
    def _get_analysis_days(self, period: str) -> int:
        """Convert period string to number of days."""
        if period == "7d":
            return 7
        elif period == "30d":
            return 30
        elif period == "90d":
            return 90
        elif period == "1y":
            return 365
        else:  # "all"
            return 365  # Cap at 1 year for performance
    
    async def _show_individual_analysis(self, days: int) -> None:
        """Show individual analysis for each selected symbol."""
        content = self.query_one("#main-content", Static)
        
        analysis_text = f"Individual Analysis ({days} days)\n" + "=" * 70 + "\n\n"
        
        for symbol in self.selected_symbols:
            # Load individual analysis
            movements = await asyncio.to_thread(self.data_loader.get_price_movements, symbol, days)
            volume_analysis = await asyncio.to_thread(self.data_loader.get_volume_analysis, symbol, days)
            
            # Load price data for sparkline
            start_date = datetime.now() - timedelta(days=days) if days < 365 else None
            df = await asyncio.to_thread(
                self.data_loader.get_historical_data_slice, 
                symbol, 
                start_date, 
                None, 
                None
            )
            
            if movements and volume_analysis:
                analysis_text += f"📊 {symbol}\n"
                
                # Add mini sparkline if we have price data
                if df is not None and len(df) > 0:
                    prices = df['close'].values.tolist()
                    sparkline = await asyncio.to_thread(
                        self.chart_generator.create_mini_sparkline, 
                        prices, 
                        40
                    )
                    analysis_text += f"  Price: {sparkline}\n"
                
                analysis_text += f"  Return: {movements['total_return']:+.2f}% | "
                analysis_text += f"Volatility: {movements['volatility']:.2f}% | "
                analysis_text += f"Win Rate: {movements['positive_days']}/{movements['period_days']}\n"
                analysis_text += f"  Best Day: +{movements['max_gain_day']:.2f}% | "
                analysis_text += f"Worst Day: {movements['max_loss_day']:.2f}% | "
                analysis_text += f"Avg Volume: {volume_analysis['avg_volume']:,.0f}\n\n"
        
        content.update(analysis_text)
    
    async def _show_comparison_table(self, days: int) -> None:
        """Show comparison table for selected symbols."""
        content = self.query_one("#main-content", Static)
        
        # Load comparison data
        comparison = await asyncio.to_thread(
            self.data_loader.get_multi_symbol_comparison, 
            self.selected_symbols, 
            days
        )
        
        if not comparison:
            content.update("Unable to load comparison data")
            return
        
        # Create comparison table text
        table_text = f"Comparison Table ({days} days)\n" + "=" * 80 + "\n\n"
        
        # Header
        table_text += f"{'Symbol':<12} {'Return %':<10} {'Volatility %':<12} {'Win Rate':<10} {'Volume Trend':<12}\n"
        table_text += "-" * 80 + "\n"
        
        # Data rows
        for symbol_data in comparison['performance_ranking']:
            win_rate = f"{symbol_data['positive_days']}/{symbol_data['positive_days'] + symbol_data['negative_days']}"
            table_text += f"{symbol_data['symbol']:<12} "
            table_text += f"{symbol_data['total_return']:+7.2f}%   "
            table_text += f"{symbol_data['volatility']:8.2f}%    "
            table_text += f"{win_rate:<10} "
            table_text += f"{symbol_data['volume_trend']:<12}\n"
        
        content.update(table_text)
    
    async def _show_performance_rankings(self, days: int) -> None:
        """Show performance rankings for selected symbols."""
        content = self.query_one("#main-content", Static)
        
        # Load comparison data
        comparison = await asyncio.to_thread(
            self.data_loader.get_multi_symbol_comparison, 
            self.selected_symbols, 
            days
        )
        
        if not comparison:
            content.update("Unable to load ranking data")
            return
        
        ranking_text = f"Performance Rankings ({days} days)\n" + "=" * 60 + "\n\n"
        
        # Performance ranking
        ranking_text += "🏆 BEST PERFORMERS (by total return)\n" + "-" * 40 + "\n"
        for i, symbol_data in enumerate(comparison['performance_ranking'][:5], 1):
            ranking_text += f"{i}. {symbol_data['symbol']: <12} {symbol_data['total_return']:+7.2f}%\n"
        
        ranking_text += "\n📊 LOWEST VOLATILITY (most stable)\n" + "-" * 40 + "\n"
        for i, symbol_data in enumerate(comparison['volatility_ranking'][:5], 1):
            ranking_text += f"{i}. {symbol_data['symbol']: <12} {symbol_data['volatility']:7.2f}%\n"
        
        ranking_text += "\n💹 HIGHEST VOLUME (most traded)\n" + "-" * 40 + "\n"
        for i, symbol_data in enumerate(comparison['volume_ranking'][:5], 1):
            ranking_text += f"{i}. {symbol_data['symbol']: <12} {symbol_data['avg_volume']:>12,.0f}\n"
        
        content.update(ranking_text)
    
    async def _show_price_chart(self, days: int) -> None:
        """Show price chart for selected symbols."""
        content = self.query_one("#main-content", Static)
        
        if not self.selected_symbols:
            content.update("No symbols selected for chart")
            return
        
        try:
            # Load multi-symbol historical data
            start_date = datetime.now() - timedelta(days=days) if days < 365 else None
            multi_data = await asyncio.to_thread(
                self.data_loader.get_multi_symbol_historical_data,
                self.selected_symbols,
                start_date,
                None
            )
            
            if not multi_data:
                content.update("Unable to load historical data for chart")
                return
            
            # Generate chart content
            chart_content = f"PRICE CHART - {len(self.selected_symbols)} SYMBOLS ({days} days)\n"
            chart_content += "=" * 80 + "\n\n"
            
            # Create the actual chart
            chart = await asyncio.to_thread(
                self.chart_generator.create_comparison_chart,
                multi_data,
                "price",
                100,  # width
                25    # height
            )
            
            chart_content += chart + "\n\n"
            
            # Add performance summary with sparklines
            performance_summary = await asyncio.to_thread(
                self.chart_generator.create_performance_summary,
                multi_data
            )
            
            chart_content += performance_summary + "\n"
            
            # Add statistical summary
            chart_content += "\nSTATISTICAL SUMMARY\n"
            chart_content += "-" * 40 + "\n"
            
            for symbol, df in multi_data.items():
                if df is not None and len(df) > 0:
                    first_price = float(df['close'].iloc[0])
                    last_price = float(df['close'].iloc[-1])
                    max_price = float(df['high'].max())
                    min_price = float(df['low'].min())
                    
                    total_return = ((last_price / first_price) - 1) * 100
                    price_range = ((max_price / min_price) - 1) * 100
                    
                    chart_content += f"{symbol:<12} Return: {total_return:+7.2f}% | "
                    chart_content += f"Range: {price_range:7.2f}% | "
                    chart_content += f"Current: ${last_price:,.2f}\n"
            
            content.update(chart_content)
            
        except Exception as e:
            content.update(f"Error creating price chart: {e}")
            self._update_status(f"Chart error: {e}")


class MLTrainingTab(Static):
    """Widget for ML model training, testing, and prediction pipeline."""
    
    def __init__(self, data_loader: CryptoDataLoader) -> None:
        super().__init__()
        self.data_loader = data_loader
        self.ml_available = ML_AVAILABLE
        
        if self.ml_available:
            self.model_manager = ModelManager("models")
            # ML Strategy mapping
            self.ml_strategies = {
                'random_forest': RandomForestStrategy,
                'gradient_boosting': GradientBoostingStrategy,
                'lstm': LSTMStrategy,
                'dqn': DQNStrategy,
                'ensemble': EnsembleMetaStrategy
            }
        else:
            self.model_manager = None
            self.ml_strategies = {}
        
        self.available_symbols = []
        self.selected_symbols = []
        self.training_tasks = {}
        self.current_training_symbol = None
        self.trained_models = {}
        
        # Default training parameters
        self.default_params = {
            'train_window': 500,
            'validation_split': 0.2,
            'retrain_frequency': 30,
            'confidence_threshold': 0.6
        }
    
    def compose(self) -> ComposeResult:
        with Vertical():
            # Header
            yield Label("ML Training Pipeline", classes="section-title")
            
            # Check if ML is available
            if not self.ml_available:
                yield Static("""
ML Training functionality is currently unavailable.

Missing dependencies detected:
- scikit-learn (for Random Forest, XGBoost)
- tensorflow (for LSTM, DQN)
- Additional ML libraries

To enable ML Training:
1. Install required dependencies:
   pip install scikit-learn tensorflow xgboost torch

2. Restart the dashboard

The ML Training tab provides:
• Multi-algorithm training (Random Forest, XGBoost, LSTM, DQN, Ensemble)
• Real-time training progress monitoring
• Hyperparameter tuning
• Model persistence and management
• Prediction generation
• Backtesting integration
                """.strip(), classes="ml-disabled-info")
                return
            
            # Symbol Selection Section
            with Horizontal(classes="ml-section"):
                with Vertical():
                    yield Label("Cryptocurrency Selection", classes="subsection-title")
                    with Horizontal():
                        yield Input(placeholder="Add symbol (e.g., BTC, ETH)", id="ml-symbol-input")
                        yield Button("Add", id="ml-add-symbol", variant="primary")
                        yield Button("Top 10", id="ml-quick-top10", variant="default")
                    
                    yield Label("Selected Cryptocurrencies:", classes="label")
                    yield Static(id="ml-selected-symbols", classes="symbols-display")
                    
                    with Horizontal():
                        yield Button("Clear All", id="ml-clear-symbols", variant="warning")  
                        yield Button("Load Data", id="ml-load-data", variant="success")
            
            # Algorithm Selection Section
            with Horizontal(classes="ml-section"):
                with Vertical():
                    yield Label("Algorithm Selection", classes="subsection-title")
                    
                    with Horizontal():
                        yield Label("Random Forest:", classes="algo-label")
                        yield Button("RF", id="ml-select-rf", classes="algo-button")
                        yield Label("XGBoost:", classes="algo-label")
                        yield Button("XGB", id="ml-select-xgb", classes="algo-button")
                        yield Label("LSTM:", classes="algo-label")
                        yield Button("LSTM", id="ml-select-lstm", classes="algo-button")
                    
                    with Horizontal():
                        yield Label("DQN:", classes="algo-label")
                        yield Button("DQN", id="ml-select-dqn", classes="algo-button")
                        yield Label("Ensemble:", classes="algo-label")
                        yield Button("ENS", id="ml-select-ensemble", classes="algo-button")
                        yield Label("All:", classes="algo-label")
                        yield Button("ALL", id="ml-select-all", classes="algo-button")
                    
                    yield Label("Selected Algorithms:", classes="label")
                    yield Static(id="ml-selected-algorithms", classes="symbols-display")
            
            # Training Configuration Section
            with Horizontal(classes="ml-section"):
                with Vertical():
                    yield Label("Training Configuration", classes="subsection-title")
                    
                    with Horizontal():
                        yield Label("Train Window:", classes="param-label")
                        yield Input(value="500", id="ml-train-window")
                        yield Label("Val Split:", classes="param-label")
                        yield Input(value="0.2", id="ml-val-split")
                    
                    with Horizontal():
                        yield Label("Confidence Threshold:", classes="param-label")
                        yield Input(value="0.6", id="ml-confidence")
                        yield Label("Hyperparameter Tuning:", classes="param-label")
                        yield Button("OFF", id="ml-hyperparameter-toggle", classes="toggle-button")
                    
                    with Horizontal():
                        yield Button("Start Training", id="ml-start-training", variant="success")
                        yield Button("Stop Training", id="ml-stop-training", variant="error")
                        yield Button("View Models", id="ml-view-models", variant="default")
            
            # Training Progress Section
            with Vertical(classes="ml-section"):
                yield Label("Training Progress", classes="subsection-title")
                yield ProgressBar(id="ml-overall-progress", show_eta=True)
                yield Static(id="ml-training-status", classes="info-panel")
                yield ProgressBar(id="ml-current-progress", show_eta=True)
                yield Log(id="ml-training-log", auto_scroll=True, max_lines=10)
            
            # Results and Model Management Section
            with Horizontal(classes="ml-section"):
                with Vertical():
                    yield Label("Model Performance", classes="subsection-title")
                    yield DataTable(id="ml-results-table")
                
                with Vertical():
                    yield Label("Model Management", classes="subsection-title") 
                    yield DataTable(id="ml-models-table")
                    
                    with Horizontal():
                        yield Button("Load Model", id="ml-load-model", variant="primary")
                        yield Button("Delete Model", id="ml-delete-model", variant="error")
                        yield Button("Export Model", id="ml-export-model", variant="default")
            
            # Prediction and Backtesting Section
            with Horizontal(classes="ml-section"):
                with Vertical():
                    yield Label("Predictions", classes="subsection-title")
                    with Horizontal():
                        yield Button("Generate Predictions", id="ml-generate-predictions", variant="primary")
                        yield Button("Run Backtest", id="ml-run-backtest", variant="success")
                    
                    yield Static(id="ml-predictions-display", classes="main-content-area")
                
                with Vertical():
                    yield Label("Backtest Results", classes="subsection-title")
                    yield Static(id="ml-backtest-results", classes="main-content-area")
    
    def on_mount(self) -> None:
        """Initialize ML tab on mount."""
        if not self.ml_available:
            return
            
        self.available_symbols = self.data_loader.get_available_symbols()[:50]
        self._update_status("ML Training Pipeline initialized. Select cryptocurrencies to begin.")
        self._update_selected_algorithms()
        self._update_models_table()
    
    @on(Input.Submitted, "#ml-symbol-input")
    def on_symbol_submitted(self, event: Input.Submitted) -> None:
        """Handle symbol input submission."""
        symbol = event.value.strip().upper()
        if symbol:
            self._add_symbol(symbol)
            event.input.value = ""
    
    @on(Button.Pressed, "#ml-add-symbol")
    def on_add_symbol(self, event: Button.Pressed) -> None:
        """Handle add symbol button."""
        symbol_input = self.query_one("#ml-symbol-input", Input)
        symbol = symbol_input.value.strip().upper()
        if symbol:
            self._add_symbol(symbol)
            symbol_input.value = ""
    
    @on(Button.Pressed, "#ml-quick-top10")
    def on_quick_top10(self, event: Button.Pressed) -> None:
        """Select top 10 cryptocurrencies."""
        top_symbols = ["BTCUSDT", "ETHUSDT", "USDCUSDT", "SOLUSDT", "XRPUSDT", 
                      "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT"]
        for symbol in top_symbols:
            if symbol in self.available_symbols and len(self.selected_symbols) < 20:
                if symbol not in self.selected_symbols:
                    self.selected_symbols.append(symbol)
        self._update_selected_symbols()
        self._update_status(f"Added top 10 cryptocurrencies ({len(self.selected_symbols)} total)")
    
    @on(Button.Pressed, "#ml-clear-symbols")
    def on_clear_symbols(self, event: Button.Pressed) -> None:
        """Clear all selected symbols."""
        self.selected_symbols = []
        self._update_selected_symbols()
        self._update_status("Cleared all selected symbols")
    
    @on(Button.Pressed, "#ml-load-data")
    def on_load_data(self, event: Button.Pressed) -> None:
        """Load data for selected symbols."""
        if not self.selected_symbols:
            self._update_status("No symbols selected")
            return
        
        self._update_status(f"Loading data for {len(self.selected_symbols)} symbols...")
        # Data is already loaded by the data_loader
        self._update_status(f"Data loaded for {len(self.selected_symbols)} symbols. Ready for training.")
    
    # Algorithm selection handlers
    @on(Button.Pressed, "#ml-select-rf")
    def on_select_rf(self, event: Button.Pressed) -> None:
        self._toggle_algorithm("random_forest")
    
    @on(Button.Pressed, "#ml-select-xgb") 
    def on_select_xgb(self, event: Button.Pressed) -> None:
        self._toggle_algorithm("gradient_boosting")
    
    @on(Button.Pressed, "#ml-select-lstm")
    def on_select_lstm(self, event: Button.Pressed) -> None:
        self._toggle_algorithm("lstm")
    
    @on(Button.Pressed, "#ml-select-dqn")
    def on_select_dqn(self, event: Button.Pressed) -> None:
        self._toggle_algorithm("dqn")
    
    @on(Button.Pressed, "#ml-select-ensemble")
    def on_select_ensemble(self, event: Button.Pressed) -> None:
        self._toggle_algorithm("ensemble")
    
    @on(Button.Pressed, "#ml-select-all")
    def on_select_all(self, event: Button.Pressed) -> None:
        """Select all algorithms."""
        self.selected_algorithms = list(self.ml_strategies.keys())
        self._update_selected_algorithms()
        self._update_status("Selected all ML algorithms")
    
    @on(Button.Pressed, "#ml-hyperparameter-toggle")
    def on_hyperparameter_toggle(self, event: Button.Pressed) -> None:
        """Toggle hyperparameter tuning."""
        button = self.query_one("#ml-hyperparameter-toggle", Button)
        if button.label == "OFF":
            button.label = "ON"
            button.variant = "success"
        else:
            button.label = "OFF"
            button.variant = "default"
    
    @on(Button.Pressed, "#ml-start-training")
    async def on_start_training(self, event: Button.Pressed) -> None:
        """Start ML training pipeline."""
        if not self.selected_symbols:
            self._update_status("Please select cryptocurrencies first")
            return
        
        if not hasattr(self, 'selected_algorithms') or not self.selected_algorithms:
            self._update_status("Please select ML algorithms first")
            return
        
        await self._start_training_pipeline()
    
    @on(Button.Pressed, "#ml-stop-training")
    def on_stop_training(self, event: Button.Pressed) -> None:
        """Stop ML training."""
        self.training_tasks.clear()
        self._update_status("Training stopped by user")
        self._log_training("Training stopped by user request")
    
    @on(Button.Pressed, "#ml-view-models")
    def on_view_models(self, event: Button.Pressed) -> None:
        """Refresh models table."""
        self._update_models_table()
        self._update_status("Model list refreshed")
    
    @on(Button.Pressed, "#ml-generate-predictions")
    async def on_generate_predictions(self, event: Button.Pressed) -> None:
        """Generate predictions using trained models."""
        await self._generate_predictions()
    
    @on(Button.Pressed, "#ml-run-backtest")
    async def on_run_backtest(self, event: Button.Pressed) -> None:
        """Run backtesting on trained models."""
        await self._run_backtesting()
    
    def _add_symbol(self, symbol: str) -> None:
        """Add a symbol to selection."""
        if not symbol.endswith('USDT') and len(symbol) <= 10:
            symbol = f"{symbol}USDT"
        
        if symbol in self.selected_symbols:
            self._update_status(f"{symbol} already selected")
            return
        
        if symbol not in self.available_symbols:
            self._update_status(f"{symbol} not found in available data")
            return
        
        if len(self.selected_symbols) >= 20:
            self._update_status("Maximum 20 symbols allowed")
            return
        
        self.selected_symbols.append(symbol)
        self._update_selected_symbols()
        self._update_status(f"Added {symbol} ({len(self.selected_symbols)}/20)")
    
    def _update_selected_symbols(self) -> None:
        """Update selected symbols display."""
        display = self.query_one("#ml-selected-symbols", Static)
        if not self.selected_symbols:
            display.update("None selected")
        else:
            symbols_text = " | ".join(self.selected_symbols)
            display.update(f"{symbols_text} ({len(self.selected_symbols)}/20)")
    
    def _toggle_algorithm(self, algorithm: str) -> None:
        """Toggle algorithm selection."""
        if not hasattr(self, 'selected_algorithms'):
            self.selected_algorithms = []
        
        if algorithm in self.selected_algorithms:
            self.selected_algorithms.remove(algorithm)
        else:
            self.selected_algorithms.append(algorithm)
        
        self._update_selected_algorithms()
    
    def _update_selected_algorithms(self) -> None:
        """Update selected algorithms display."""
        if not hasattr(self, 'selected_algorithms'):
            self.selected_algorithms = ['random_forest']  # Default selection
        
        display = self.query_one("#ml-selected-algorithms", Static)
        if not self.selected_algorithms:
            display.update("None selected")
        else:
            algo_names = {
                'random_forest': 'Random Forest',
                'gradient_boosting': 'XGBoost',
                'lstm': 'LSTM',
                'dqn': 'DQN',
                'ensemble': 'Ensemble'
            }
            algo_text = " | ".join([algo_names.get(algo, algo) for algo in self.selected_algorithms])
            display.update(f"{algo_text} ({len(self.selected_algorithms)} algorithms)")
    
    def _update_status(self, message: str) -> None:
        """Update training status."""
        status = self.query_one("#ml-training-status", Static)
        timestamp = datetime.now().strftime("%H:%M:%S")
        status.update(f"[{timestamp}] {message}")
    
    def _log_training(self, message: str) -> None:
        """Add message to training log."""
        log = self.query_one("#ml-training-log", Log)
        timestamp = datetime.now().strftime("%H:%M:%S")
        log.write_line(f"[{timestamp}] {message}")
    
    @work(exclusive=False)
    async def _start_training_pipeline(self) -> None:
        """Start the ML training pipeline."""
        try:
            self._update_status("Starting ML training pipeline...")
            self._log_training("Starting training pipeline")
            
            # Get training parameters
            train_window = int(self.query_one("#ml-train-window", Input).value or "500")
            val_split = float(self.query_one("#ml-val-split", Input).value or "0.2")
            confidence = float(self.query_one("#ml-confidence", Input).value or "0.6")
            use_hypertuning = self.query_one("#ml-hyperparameter-toggle", Button).label == "ON"
            
            total_tasks = len(self.selected_symbols) * len(self.selected_algorithms)
            completed_tasks = 0
            
            # Update overall progress
            overall_progress = self.query_one("#ml-overall-progress", ProgressBar)
            overall_progress.update(total=total_tasks, progress=0)
            
            # Train models for each symbol and algorithm combination
            for symbol in self.selected_symbols:
                for algorithm in self.selected_algorithms:
                    try:
                        self.current_training_symbol = symbol
                        self._update_status(f"Training {algorithm} on {symbol}...")
                        self._log_training(f"Starting {algorithm} training for {symbol}")
                        
                        # Load data for symbol
                        df = await asyncio.to_thread(self.data_loader.load_symbol_data, symbol)
                        
                        if df is None or len(df) < train_window:
                            self._log_training(f"Insufficient data for {symbol}: {len(df) if df is not None else 0} samples")
                            completed_tasks += 1
                            continue
                        
                        # Create and configure strategy
                        strategy_class = self.ml_strategies[algorithm]
                        strategy = strategy_class(
                            train_window=train_window,
                            confidence_threshold=confidence,
                            use_hyperparameter_tuning=use_hypertuning
                        )
                        
                        # Update current task progress
                        current_progress = self.query_one("#ml-current-progress", ProgressBar)
                        current_progress.update(total=100, progress=0)
                        
                        # Train model (this is where the actual training happens)
                        current_progress.update(progress=25)
                        signals = await asyncio.to_thread(strategy.generate_signals, df)
                        current_progress.update(progress=75)
                        
                        # Get model stats
                        stats = strategy.get_model_stats()
                        current_progress.update(progress=100)
                        
                        # Store trained model
                        model_key = f"{symbol}_{algorithm}"
                        self.trained_models[model_key] = {
                            'strategy': strategy,
                            'symbol': symbol,
                            'algorithm': algorithm,
                            'stats': stats,
                            'signals': signals,
                            'trained_at': datetime.now()
                        }
                        
                        self._log_training(f"Completed {algorithm} for {symbol} - Accuracy: {stats.get('latest_training', {}).get('accuracy', 'N/A')}")
                        
                    except Exception as e:
                        self._log_training(f"Error training {algorithm} on {symbol}: {str(e)}")
                    
                    completed_tasks += 1
                    overall_progress.update(progress=completed_tasks)
            
            # Update results table
            self._update_results_table()
            self._update_status(f"Training completed! Trained {len(self.trained_models)} models.")
            self._log_training(f"Training pipeline completed. {len(self.trained_models)} models trained.")
            
        except Exception as e:
            self._update_status(f"Training error: {str(e)}")
            self._log_training(f"Training pipeline error: {str(e)}")
    
    def _update_results_table(self) -> None:
        """Update the results table with training metrics."""
        table = self.query_one("#ml-results-table", DataTable)
        table.clear(columns=True)
        
        if not self.trained_models:
            table.add_columns("Status")
            table.add_row("No trained models available")
            return
        
        table.add_columns("Symbol", "Algorithm", "Accuracy", "F1-Score", "Signals", "Trained At")
        
        for model_key, model_data in self.trained_models.items():
            stats = model_data['stats']
            latest_training = stats.get('latest_training', {})
            
            signals = model_data.get('signals', pd.Series())
            buy_signals = (signals == 1).sum() if not signals.empty else 0
            sell_signals = (signals == -1).sum() if not signals.empty else 0
            
            table.add_row(
                model_data['symbol'],
                model_data['algorithm'].replace('_', ' ').title(),
                f"{latest_training.get('accuracy', 0):.3f}",
                f"{latest_training.get('f1_score', 0):.3f}",
                f"B:{buy_signals} S:{sell_signals}",
                model_data['trained_at'].strftime("%H:%M:%S")
            )
    
    def _update_models_table(self) -> None:
        """Update the saved models table."""
        table = self.query_one("#ml-models-table", DataTable)
        table.clear(columns=True)
        
        try:
            saved_models = self.model_manager.list_models()
            
            if not saved_models:
                table.add_columns("Status")
                table.add_row("No saved models found")
                return
            
            table.add_columns("Model ID", "Type", "Accuracy", "Date")
            
            for model in saved_models[:10]:  # Show last 10 models
                performance = model.get('performance_metrics', {})
                accuracy = performance.get('accuracy', 0)
                
                table.add_row(
                    model['model_id'][:20] + "..." if len(model['model_id']) > 20 else model['model_id'],
                    model['model_type'].replace('_', ' ').title(),
                    f"{accuracy:.3f}",
                    model['timestamp'][:8]
                )
        
        except Exception as e:
            table.add_columns("Error")
            table.add_row(f"Error loading models: {str(e)}")
    
    @work(exclusive=False)
    async def _generate_predictions(self) -> None:
        """Generate predictions using trained models."""
        if not self.trained_models:
            self._update_status("No trained models available for predictions")
            return
        
        try:
            self._update_status("Generating predictions...")
            predictions_text = "PREDICTIONS SUMMARY\n" + "=" * 50 + "\n\n"
            
            for model_key, model_data in self.trained_models.items():
                strategy = model_data['strategy']
                symbol = model_data['symbol']
                algorithm = model_data['algorithm']
                
                # Load latest data
                df = await asyncio.to_thread(self.data_loader.load_symbol_data, symbol)
                
                if df is not None and len(df) > 0:
                    # Get next day prediction
                    prediction = await asyncio.to_thread(strategy.predict_next_day, df)
                    
                    predictions_text += f"📊 {symbol} ({algorithm.replace('_', ' ').title()})\n"
                    predictions_text += f"   Signal: {prediction.get('signal', 'HOLD')}\n"
                    predictions_text += f"   Confidence: {prediction.get('confidence', 0):.2f}\n"
                    
                    if 'probabilities' in prediction and prediction['probabilities']:
                        probs = prediction['probabilities']
                        predictions_text += f"   Probabilities - Buy: {probs.get('buy', 0):.2f}, "
                        predictions_text += f"Hold: {probs.get('hold', 0):.2f}, Sell: {probs.get('sell', 0):.2f}\n"
                    
                    predictions_text += "\n"
            
            display = self.query_one("#ml-predictions-display", Static)
            display.update(predictions_text)
            self._update_status("Predictions generated successfully")
            
        except Exception as e:
            self._update_status(f"Error generating predictions: {str(e)}")
    
    @work(exclusive=False)
    async def _run_backtesting(self) -> None:
        """Run backtesting on trained models."""
        if not self.trained_models:
            self._update_status("No trained models available for backtesting")
            return
        
        try:
            self._update_status("Running backtesting...")
            backtest_text = "BACKTEST RESULTS\n" + "=" * 40 + "\n\n"
            
            for model_key, model_data in self.trained_models.items():
                strategy = model_data['strategy']
                symbol = model_data['symbol']
                algorithm = model_data['algorithm']
                
                # Load data for backtesting
                df = await asyncio.to_thread(self.data_loader.load_symbol_data, symbol)
                
                if df is not None and len(df) > 100:
                    # Run simple backtest simulation
                    signals = model_data.get('signals')
                    if signals is not None and not signals.empty:
                        # Calculate basic performance metrics
                        returns = df['close'].pct_change()
                        strategy_returns = returns * signals.shift(1)
                        
                        total_return = (1 + strategy_returns).prod() - 1
                        sharpe_ratio = strategy_returns.mean() / strategy_returns.std() * np.sqrt(252) if strategy_returns.std() > 0 else 0
                        max_drawdown = (strategy_returns.cumsum() - strategy_returns.cumsum().expanding().max()).min()
                        
                        win_rate = (strategy_returns > 0).sum() / len(strategy_returns.dropna())
                        
                        backtest_text += f"📈 {symbol} ({algorithm.replace('_', ' ').title()})\n"
                        backtest_text += f"   Total Return: {total_return:.2%}\n"
                        backtest_text += f"   Sharpe Ratio: {sharpe_ratio:.2f}\n"
                        backtest_text += f"   Max Drawdown: {max_drawdown:.2%}\n"
                        backtest_text += f"   Win Rate: {win_rate:.2%}\n\n"
            
            display = self.query_one("#ml-backtest-results", Static)
            display.update(backtest_text)
            self._update_status("Backtesting completed successfully")
            
        except Exception as e:
            self._update_status(f"Error running backtesting: {str(e)}")


class CryptoDashboard(App):
    """Main cryptocurrency dashboard application."""
    
    # Enable mouse support
    ENABLE_COMMAND_PALETTE = False  # Disable command palette for cleaner experience
    
    CSS = """
    .section-title {
        text-style: bold;
        color: $accent;
        margin: 1 0;
    }
    
    .subsection-title {
        text-style: bold;
        color: $primary;
        margin: 1 0;
    }
    
    .symbol-selector {
        margin: 1 0;
        height: 3;
    }
    
    .symbol-info {
        background: $surface;
        border: solid $primary;
        padding: 1;
        margin: 1 0;
    }
    
    .search-bar {
        margin: 1 0;
        height: 3;
    }
    
    .period-selector {
        margin: 1 0;
        height: 3;
    }
    
    .info-panel {
        background: $surface;
        border: solid $primary;
        padding: 1;
        margin: 1 0;
    }
    
    .selected-symbols {
        margin: 1 0;
        height: 3;
    }
    
    .symbols-display {
        background: $surface;
        border: solid $secondary;
        padding: 0 1;
        margin: 0 1;
        width: 1fr;
    }
    
    .quick-select {
        margin: 1 0;
        height: 3;
    }
    
    .main-content-area {
        background: $surface;
        border: solid $primary;
        padding: 1;
        margin: 1 0;
        height: 1fr;
        overflow-y: auto;
    }
    
    DataTable {
        margin: 1 0;
    }
    
    Input {
        width: 1fr;
        margin-right: 1;
    }
    
    Button {
        min-width: 8;
    }
    
    .label {
        width: auto;
        min-width: 8;
        content-align: center middle;
    }
    
    /* ML Training Tab Styles */
    .ml-section {
        margin: 1 0;
        border: solid $primary;
        padding: 1;
    }
    
    .algo-label {
        width: auto;
        min-width: 12;
        content-align: right middle;
        margin-right: 1;
    }
    
    .algo-button {
        min-width: 6;
        max-width: 6;
        margin-right: 1;
    }
    
    .param-label {
        width: auto;
        min-width: 15;
        content-align: right middle;
        margin-right: 1;
    }
    
    .toggle-button {
        min-width: 6;
        max-width: 6;
    }
    
    #ml-symbol-input {
        width: 1fr;
        margin-right: 1;
    }
    
    #ml-train-window, #ml-val-split, #ml-confidence {
        width: 8;
        margin-right: 2;
    }
    
    #ml-training-log {
        height: 10;
        border: solid $secondary;
        background: $surface;
        margin: 1 0;
    }
    
    #ml-predictions-display, #ml-backtest-results {
        height: 15;
        overflow-y: auto;
    }
    
    #ml-results-table, #ml-models-table {
        height: 12;
        margin: 1 0;
    }
    
    .ml-disabled-info {
        background: $surface;
        border: solid $warning;
        padding: 2;
        margin: 2;
        text-align: center;
    }
    """
    
    TITLE = "Cryptocurrency Dashboard"
    SUB_TITLE = "Real-time crypto market analysis"
    
    def __init__(self) -> None:
        super().__init__()
        self.data_loader = CryptoDataLoader("binance_historical_data")
    
    def compose(self) -> ComposeResult:
        yield Header()
        
        with TabbedContent(initial="market-overview"):
            with TabPane("Market Overview", id="market-overview"):
                yield MarketOverviewTab(self.data_loader)
            
            with TabPane("Symbol Details", id="symbol-details"):
                yield SymbolDetailTab(self.data_loader)
            
            with TabPane("Search", id="search"):
                yield SearchTab(self.data_loader)
            
            with TabPane("Historical Data", id="historical-data"):
                yield HistoricalDataTab(self.data_loader)
            
            with TabPane("ML Training", id="ml-training"):
                yield MLTrainingTab(self.data_loader)
            
            with TabPane("About", id="about"):
                yield Static("""
# Cryptocurrency Dashboard

This dashboard provides comprehensive analysis of cryptocurrency market data
downloaded from Binance API.

## Features:
- Market overview with top gainers, losers, and volume leaders
- Detailed symbol analysis with price and volume statistics
- Symbol search and filtering
- Real-time market statistics

## Data Source:
- Binance API (free tier)
- Historical daily (1d) klines data
- Top 100 cryptocurrencies by trading volume

## Navigation:
- **Mouse**: Click on tabs, buttons, and input fields
- **Keyboard**: Use Tab/Shift+Tab to navigate between elements
- Use arrow keys to navigate tables and lists
- Press Enter to activate buttons
- Type in input fields and press Enter to submit
- Scroll with mouse wheel or Page Up/Down keys

## Created with:
- Python 3.8+
- Textual (Terminal UI framework)
- Pandas (Data processing)
- Binance Connector (API access)

Press Ctrl+C to exit the dashboard.
                """.strip(), classes="about-content")
        
        yield Footer()
    
    async def on_mount(self) -> None:
        """Initialize the dashboard on startup."""
        self.title = "Crypto Dashboard"
        self.sub_title = f"Data from {self.data_loader.data_dir}"
        
        # Validate data integrity on startup
        try:
            validation_report = await asyncio.to_thread(self.data_loader.validate_data_integrity)
            
            if not validation_report['summary_exists']:
                self.notify("Warning: No download summary found", severity="warning")
            elif validation_report['valid_symbols'] == 0:
                self.notify("Warning: No valid symbol data found", severity="warning")
            else:
                self.notify(
                    f"Loaded data for {validation_report['valid_symbols']} symbols", 
                    severity="information"
                )
                
        except Exception as e:
            self.notify(f"Error validating data: {e}", severity="error")


def main():
    """Run the cryptocurrency dashboard."""
    app = CryptoDashboard()
    app.run()


if __name__ == "__main__":
    main()