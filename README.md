# Crypto Historical Data Downloader

A Python script to download historical cryptocurrency data for the top 100 coins by market capitalization using the CoinGecko API.

## Features

- Downloads historical data from coin inception to current day
- Fetches top 100 cryptocurrencies by market cap
- Saves data in both JSON and CSV formats
- Includes price, market cap, and volume data
- Respects API rate limits
- Comprehensive error handling and logging
- Well-tested with 84% code coverage

## Installation

1. Clone or download the script
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) Set your CoinGecko API key:

```bash
export COINGECKO_API_KEY="your-api-key-here"
```

## Requirements

- Python 3.7+
- pycoingecko>=3.1.0
- pytest>=7.0.0 (for testing)
- pytest-cov>=4.0.0 (for coverage)

## Usage

### Basic Usage

```python
from crypto_data_downloader import CryptoDataDownloader

# Create downloader instance
downloader = CryptoDataDownloader(
    output_dir="crypto_historical_data",
    rate_limit_delay=1.5  # Delay between API calls in seconds
)

# Or with explicit API key
downloader = CryptoDataDownloader(
    output_dir="crypto_historical_data",
    rate_limit_delay=1.5,
    api_key="your-api-key-here"  # Optional, will use COINGECKO_API_KEY env var if not provided
)

# Download data for top 100 coins
summary = downloader.download_top_coins_data(limit=100)
```

### Command Line Usage

```bash
python crypto_data_downloader.py
```

This will:
1. Fetch the top 100 cryptocurrencies by market cap
2. Download historical data for each coin from its inception date
3. Save data to `crypto_historical_data/` directory

### Custom Usage Examples

```python
# Download top 50 coins instead of 100
downloader = CryptoDataDownloader()
summary = downloader.download_top_coins_data(limit=50)

# Get specific coin data
coin_info = {'id': 'bitcoin', 'symbol': 'btc', 'name': 'Bitcoin', 'market_cap_rank': 1}
data = downloader.download_coin_data(coin_info)

# Get historical data for a specific date range
from_timestamp = int(datetime(2020, 1, 1).timestamp())
to_timestamp = int(datetime(2023, 12, 31).timestamp())
historical_data = downloader.get_historical_data('bitcoin', from_timestamp, to_timestamp)
```

## Output Structure

The script creates the following directory structure:

```
crypto_historical_data/
├── json/
│   ├── bitcoin_btc.json
│   ├── ethereum_eth.json
│   ├── ...
│   └── download_summary.json
└── csv/
    ├── bitcoin_btc.csv
    ├── ethereum_eth.csv
    └── ...
```

### JSON Format

Each JSON file contains:
- `coin_id`: CoinGecko ID
- `symbol`: Coin symbol
- `name`: Full coin name
- `current_rank`: Market cap rank at download time
- `inception_date`: Genesis/inception date
- `download_date`: When data was downloaded
- `data_points`: Number of historical data points
- `historical_data`: Object containing:
  - `prices`: Array of [timestamp, price] pairs
  - `market_caps`: Array of [timestamp, market_cap] pairs
  - `total_volumes`: Array of [timestamp, volume] pairs

### CSV Format

Each CSV file contains columns:
- `timestamp`: Unix timestamp (milliseconds)
- `date`: ISO formatted date string
- `price_usd`: Price in USD
- `market_cap_usd`: Market capitalization in USD
- `volume_usd`: 24h trading volume in USD

## API Keys and Rate Limits

### API Key Types

The script supports three API access levels:

1. **Public API (No Key)**: Limited rate limits, 365-day historical data limit
2. **Demo API Key**: Higher rate limits, still has 365-day limit
3. **Pro API Key**: Highest rate limits, full historical data access

The script automatically detects the key type:
- Pro keys typically start with "CG-"
- Demo keys are any other format

### Setting Your API Key

You can provide your API key in two ways:

1. **Environment Variable (Recommended)**:
   ```bash
   export COINGECKO_API_KEY="your-api-key-here"
   python crypto_data_downloader.py
   ```

2. **Direct Parameter**:
   ```python
   downloader = CryptoDataDownloader(api_key="your-api-key-here")
   ```

### Rate Limits

- **Public API**: ~10-50 calls/minute
- **Demo API**: ~500 calls/minute
- **Pro API**: Based on your plan (typically 10,000+ calls/minute)
- The script includes a configurable delay between API calls (default: 1.5 seconds)
- Additional breaks every 10 coins to be respectful of the API

## Testing

Run the test suite:

```bash
# Run all tests
python -m pytest test_crypto_data_downloader.py -v

# Run with coverage
python -m pytest test_crypto_data_downloader.py --cov=crypto_data_downloader --cov-report=term-missing

# Run integration tests (makes real API calls)
RUN_INTEGRATION_TESTS=1 python -m pytest test_crypto_data_downloader.py -v
```

## Error Handling

The script handles various error scenarios:
- API rate limiting
- Network errors
- Missing coin data
- Invalid genesis dates
- Failed API calls

Failed downloads are logged and reported in the summary without stopping the entire process.

## Logging

The script provides detailed logging information:
- Progress updates for each coin
- Download statistics
- Error messages for failed downloads
- Summary of successful/failed downloads

## Example Output

```
2024-01-15 10:00:00 - __main__ - INFO - Fetching top 100 coins by market cap...
2024-01-15 10:00:01 - __main__ - INFO - Found 100 coins to process

Processing coin 1/100
2024-01-15 10:00:02 - __main__ - INFO - Processing bitcoin (BTC)...
2024-01-15 10:00:03 - __main__ - INFO - Downloading data from 2009-01-03 to today...
2024-01-15 10:00:05 - __main__ - INFO - Saved JSON data to crypto_historical_data/json/bitcoin_btc.json
2024-01-15 10:00:05 - __main__ - INFO - Saved CSV data to crypto_historical_data/csv/bitcoin_btc.csv (5475 rows)

...

==================================================
Download completed in 1523.45 seconds
Successful: 98/100
Failed: 2/100
Data saved to: crypto_historical_data
```

## License

This project is open source and available under the MIT License.

## Trading Simulation

After training ML models with `run_ml_evaluation.sh`, you can simulate real trading scenarios:

### Quick Start

```bash
# First, train the ML models
./run_ml_evaluation.sh --coins 20 --algorithms all --tuning adaptive

# Then run trading simulation
./simulate_trading.sh --months 24 --charts
```

### Features

- **Realistic Trading**: Simulates daily trades with market hours, fees, and minimum trade amounts
- **Confidence-Based Allocation**: Position sizes based on ML model confidence scores
- **Rolling 30-Day Periods**: Each month starts fresh with $1000 capital
- **Comprehensive Metrics**: Sharpe ratio, max drawdown, win rate, profit factor
- **Comparison Analysis**: Shows performance with/without fees vs buy-and-hold
- **Detailed Reports**: Markdown formatted reports with charts and statistics

### Usage Options

```bash
./simulate_trading.sh [OPTIONS]

OPTIONS:
    --months NUM        Number of months to simulate (default: 24)
    --charts            Generate visualization charts
    --output FILE       Output report filename (default: trading_simulation_report.md)
    --help              Show help message

EXAMPLES:
    ./simulate_trading.sh                          # Run with defaults
    ./simulate_trading.sh --months 12 --charts    # 12 months with charts
    ./simulate_trading.sh --months 6 --output custom_report.md
```

### Trading Parameters

- **Initial Capital**: $1000 per month
- **Trading Fee**: 0.1% per trade
- **Minimum Trade**: $10
- **Max Position Size**: 25% of portfolio
- **Market Hours**: 9 AM - 5 PM (weekdays only)

### Output

The simulation generates:
- `trading_simulation_report.md`: Comprehensive performance report
- `trading_charts/`: Visualization directory (if --charts used)
  - `trading_performance.png`: Returns and portfolio value charts
  - `returns_distribution.png`: Distribution of monthly returns

### Report Contents

- Executive summary with average returns
- Monthly performance table
- Risk metrics (Sharpe ratio, drawdown)
- Trading patterns analysis
- Best/worst period details
- Comparison vs buy-and-hold strategy

## Disclaimer

This tool is for educational and research purposes. Please respect CoinGecko's API terms of service and rate limits. Consider upgrading to a paid API plan for production use or high-frequency data collection.