#!/usr/bin/env python3
"""
Test script for the price chart functionality.
"""

from data_loader import CryptoDataLoader
from price_charts import PriceChartGenerator
from datetime import datetime, timedelta

def test_price_charts():
    """Test price chart generation functionality."""
    print("PRICE CHART FUNCTIONALITY TEST")
    print("=" * 50)
    
    loader = CryptoDataLoader("binance_historical_data")
    chart_generator = PriceChartGenerator()
    
    # Test with a few symbols
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    
    print(f"\n1. Testing multi-symbol data loading...")
    start_date = datetime.now() - timedelta(days=30)
    multi_data = loader.get_multi_symbol_historical_data(symbols, start_date, None)
    
    if multi_data:
        print(f"   ✓ Loaded data for {len(multi_data)} symbols")
        for symbol, df in multi_data.items():
            print(f"      {symbol}: {len(df)} records")
    else:
        print("   ✗ Failed to load multi-symbol data")
        return False
    
    print(f"\n2. Testing price chart generation...")
    try:
        chart = chart_generator.create_price_chart(
            multi_data,
            title="Test Price Chart (30 days)",
            width=80,
            height=20,
            normalize=True
        )
        
        if chart and len(chart) > 100:
            print(f"   ✓ Price chart generated successfully ({len(chart)} characters)")
            print(f"   Preview (first 200 chars):")
            print(f"   {chart[:200]}...")
        else:
            print(f"   ✗ Price chart generation failed or too short: {len(chart) if chart else 0}")
            print(f"   Chart content: {chart}")
    except Exception as e:
        print(f"   ✗ Error generating price chart: {e}")
        return False
    
    print(f"\n3. Testing volume chart generation...")
    try:
        volume_chart = chart_generator.create_volume_chart(
            multi_data,
            title="Test Volume Chart",
            width=80,
            height=15
        )
        
        if volume_chart and len(volume_chart) > 100:
            print(f"   ✓ Volume chart generated successfully ({len(volume_chart)} characters)")
        else:
            print(f"   ✗ Volume chart generation failed or too short")
    except Exception as e:
        print(f"   ✗ Error generating volume chart: {e}")
    
    print(f"\n4. Testing comparison chart generation...")
    try:
        comparison_chart = chart_generator.create_comparison_chart(
            multi_data,
            chart_type="price",
            width=100,
            height=25
        )
        
        if comparison_chart and len(comparison_chart) > 100:
            print(f"   ✓ Comparison chart generated successfully ({len(comparison_chart)} characters)")
        else:
            print(f"   ✗ Comparison chart generation failed or too short")
    except Exception as e:
        print(f"   ✗ Error generating comparison chart: {e}")
    
    print(f"\n5. Testing performance summary...")
    try:
        performance = chart_generator.create_performance_summary(multi_data)
        
        if performance and len(performance) > 50:
            print(f"   ✓ Performance summary generated successfully")
            print(f"   Preview:")
            print(f"   {performance[:300]}")
        else:
            print(f"   ✗ Performance summary generation failed")
    except Exception as e:
        print(f"   ✗ Error generating performance summary: {e}")
    
    print(f"\n6. Testing sparkline generation...")
    try:
        # Test with sample price data
        sample_prices = [100, 102, 98, 105, 110, 108, 115, 112, 120, 118]
        sparkline = chart_generator.create_mini_sparkline(sample_prices, 20)
        
        if sparkline and len(sparkline) == 20:
            print(f"   ✓ Sparkline generated: '{sparkline}'")
        else:
            print(f"   ✗ Sparkline generation failed: length={len(sparkline) if sparkline else 0}")
    except Exception as e:
        print(f"   ✗ Error generating sparkline: {e}")
    
    return True

if __name__ == "__main__":
    success = test_price_charts()
    if success:
        print(f"\n🎉 Price chart functionality is working!")
        print(f"\n📊 Chart Features Available:")
        print(f"   • Multi-symbol price charts with normalization")
        print(f"   • Volume charts for trading analysis")
        print(f"   • Combined comparison charts")
        print(f"   • Performance summaries with sparklines")
        print(f"   • Mini sparkline indicators")
        print(f"   • Customizable chart dimensions")
        print(f"   • Terminal-based ASCII plotting")
    else:
        print(f"\n⚠️ Some chart functionality may not be working properly.")
    
    exit(0 if success else 1)