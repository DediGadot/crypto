# Cryptocurrency Terminal Dashboard

A comprehensive terminal-based dashboard for viewing cryptocurrency market data using Textual.

## Features

### 📊 Market Overview
- Real-time market statistics for top 100 cryptocurrencies
- Top gainers and losers (24h performance)
- Highest volume trading pairs
- Market-wide statistics and trends

### 🔍 Symbol Details
- Detailed analysis for any cryptocurrency
- Price statistics (all-time high/low, volatility)
- Volume analysis and trading metrics
- Recent performance (30-day returns)

### 🔎 Search & Filter
- Search cryptocurrencies by symbol or name
- Real-time search results with key metrics
- Quick access to symbol information

### 📈 Historical Data Explorer
- Interactive exploration of historical price data
- Flexible time period selection (7d, 30d, 90d, 1y, all data)
- Multiple aggregation levels (daily, weekly, monthly, quarterly, yearly)
- Advanced price movement analysis with volatility metrics
- Volume trend analysis and trading patterns
- OHLC (Open-High-Low-Close) period summaries

### 📊 Data Analytics
- Correlation analysis between cryptocurrencies
- Historical price data processing
- Statistical analysis and insights

## Installation & Setup

### Prerequisites
- Python 3.8+
- Downloaded cryptocurrency data (using `binance_crypto_data_downloader.py`)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Required Python Packages
- `textual>=0.50.0` - Terminal UI framework
- `pandas>=2.0.0` - Data processing
- `numpy>=1.24.0` - Numerical computations
- `rich>=13.0.0` - Rich text formatting

## Usage

### 1. Download Cryptocurrency Data
First, ensure you have cryptocurrency data by running the data downloader:
```bash
python binance_crypto_data_downloader.py
```

This will create a `binance_historical_data/` directory with:
- JSON files containing complete symbol data
- CSV files with historical price data
- Download summary and metadata

### 2. Launch the Dashboard
```bash
python crypto_dashboard.py
```

### 3. Test the Components (Optional)
Run the test suite to verify everything is working:
```bash
python test_dashboard.py
```

## Dashboard Navigation

### Keyboard Controls
- **Tab/Shift+Tab**: Navigate between UI elements
- **Arrow Keys**: Navigate tables and lists
- **Enter**: Activate buttons and submit forms
- **Ctrl+C**: Exit the dashboard

### Tabs
1. **Market Overview**: Market-wide statistics and top performers
2. **Symbol Details**: Detailed analysis for specific cryptocurrencies
3. **Search**: Find and filter cryptocurrencies
4. **Historical Data**: Interactive historical data exploration with advanced analytics
5. **About**: Dashboard information and help

## Data Sources

- **Source**: Binance API (free tier)
- **Data Type**: Historical daily (1d) klines/candlestick data
- **Coverage**: Top 100+ cryptocurrencies by trading volume
- **Update**: Manual (re-run data downloader to refresh)

## File Structure

```
crypto/
├── crypto_dashboard.py          # Main dashboard application
├── data_loader.py              # Data loading and processing
├── test_dashboard.py           # Test suite
├── binance_crypto_data_downloader.py  # Data downloader
├── requirements.txt            # Python dependencies
├── binance_historical_data/    # Downloaded data directory
│   ├── json/                   # Complete symbol data (JSON)
│   └── csv/                    # Historical price data (CSV)
└── README_DASHBOARD.md         # This file
```

## Features in Detail

### Market Overview Tab
- **Live Statistics**: Total volume, average change, market sentiment
- **Top Gainers**: Best performing cryptocurrencies (24h)
- **Top Losers**: Worst performing cryptocurrencies (24h)
- **Volume Leaders**: Highest trading volume pairs

### Symbol Details Tab
- **Search**: Enter symbol (e.g., "BTC", "BTCUSDT", "ETH")
- **Price Analysis**: Current price, 24h change, all-time high/low
- **Volume Metrics**: Trading volume, quote volume, averages
- **Performance**: 30-day returns and price ranges

### Search Tab
- **Flexible Search**: Search by symbol or base asset name
- **Live Results**: Real-time filtering of available symbols
- **Key Metrics**: Price, 24h change, volume for each result

### Historical Data Tab
- **Symbol Selection**: Enter any cryptocurrency symbol (auto-detects USDT pairs)
- **Time Period Controls**: Choose from 7 days, 30 days, 90 days, 1 year, or all available data
- **Aggregation Options**: View data as daily, weekly, monthly, quarterly, or yearly summaries
- **Data Range Information**: Complete overview of available historical data coverage
- **Price Analysis**: 
  - Total return and average daily return calculations
  - Volatility metrics and risk assessment
  - Best and worst performing days
  - Win/loss ratio analysis
- **Volume Analysis**: 
  - Trading volume trends and patterns
  - High/low volume day identification
  - Quote volume tracking
- **OHLC Summaries**: Aggregated Open-High-Low-Close data for different time periods
- **Interactive Controls**: Real-time updates when changing periods or aggregation levels

## Technical Details

### Data Processing
- **Pandas DataFrames**: Efficient data manipulation and analysis
- **Statistical Calculations**: Volatility, correlations, performance metrics
- **Caching**: Intelligent caching for improved performance

### UI Framework
- **Textual**: Modern terminal UI with reactive components
- **Async Operations**: Non-blocking data loading and processing
- **Rich Text**: Formatted tables, charts, and statistics

### Performance
- **Lazy Loading**: Data loaded on-demand for better startup times
- **Background Processing**: Heavy calculations run in background
- **Memory Efficient**: Optimized data structures and caching

## Troubleshooting

### Common Issues

**1. "No data found" errors**
- Ensure you've run `binance_crypto_data_downloader.py` first
- Check that `binance_historical_data/` directory exists and contains files

**2. Dashboard won't start**
- Verify all dependencies are installed: `pip install -r requirements.txt`
- Check Python version: requires Python 3.8+

**3. Slow performance**
- First load may be slow while processing 100 symbols
- Subsequent navigation should be faster due to caching

**4. Search not working**
- Try different search terms (e.g., "BTC" instead of "Bitcoin")
- Ensure the symbol exists in downloaded data

### Data Validation
Run the test suite to validate your data:
```bash
python test_dashboard.py
```

This will check:
- Data file integrity
- Symbol data consistency
- Loading performance
- Feature functionality

## Future Enhancements

Potential improvements for the dashboard:
- 📈 Real-time price charts and candlestick plots
- 💼 Portfolio tracking and management
- 🔔 Price alerts and notifications
- 📊 Technical analysis indicators
- 🌐 Live data feeds (WebSocket integration)
- 📱 Export functionality (CSV, PDF reports)

## Support

For issues or questions:
1. Run the test suite: `python test_dashboard.py`
2. Check data integrity and file permissions
3. Verify all dependencies are correctly installed
4. Review terminal size (minimum 80x24 recommended)

## License

This dashboard is part of the cryptocurrency data analysis toolkit. Use responsibly and in accordance with data provider terms of service.

---

**Created with**: Python, Textual, Pandas, and Binance API data.
**Last Updated**: 2025-08-01