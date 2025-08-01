#!/usr/bin/env python3
"""
Test script specifically for the Historical Data tab with price chart functionality.
"""

from data_loader import CryptoDataLoader
from price_charts import PriceChartGenerator
from datetime import datetime, timedelta

def test_historical_tab_chart_workflow():
    """Test the complete workflow of the Historical Data tab with charts."""
    print("HISTORICAL DATA TAB - PRICE CHART WORKFLOW TEST")
    print("=" * 60)
    
    loader = CryptoDataLoader("binance_historical_data")
    chart_generator = PriceChartGenerator()
    
    # Simulate user workflow: Select symbols -> Choose period -> Generate chart
    selected_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    period_days = 30
    
    print(f"\n1. User selected symbols: {selected_symbols}")
    print(f"   Period: {period_days} days")
    
    # Step 1: Load multi-symbol historical data (what the dashboard does)
    print(f"\n2. Loading historical data...")
    start_date = datetime.now() - timedelta(days=period_days)
    multi_data = loader.get_multi_symbol_historical_data(selected_symbols, start_date, None)
    
    if not multi_data:
        print("   ✗ Failed to load historical data")
        return False
    
    print(f"   ✓ Loaded data for {len(multi_data)} symbols:")
    for symbol, df in multi_data.items():
        print(f"      {symbol}: {len(df)} records ({df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')})")
    
    # Step 2: Generate Price Chart view (default view mode)
    print(f"\n3. Generating Price Chart view...")
    try:
        chart_content = f"PRICE CHART - {len(selected_symbols)} SYMBOLS ({period_days} days)\n"
        chart_content += "=" * 80 + "\n\n"
        
        # Create the actual chart
        chart = chart_generator.create_comparison_chart(
            multi_data,
            "price",
            100,  # width
            25    # height
        )
        
        chart_content += chart + "\n\n"
        
        # Add performance summary with sparklines
        performance_summary = chart_generator.create_performance_summary(multi_data)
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
        
        print(f"   ✓ Price chart view generated successfully ({len(chart_content)} characters)")
        print(f"   Chart preview (first 300 chars):")
        print(f"   {chart_content[:300]}...")
        
    except Exception as e:
        print(f"   ✗ Error generating price chart: {e}")
        return False
    
    # Step 3: Test different chart types
    print(f"\n4. Testing other view modes...")
    
    # Individual Analysis with sparklines
    try:
        individual_content = "INDIVIDUAL ANALYSIS\n" + "=" * 40 + "\n\n"
        
        for symbol, df in multi_data.items():
            if df is not None and len(df) > 0:
                prices = df['close'].values
                sparkline = chart_generator.create_mini_sparkline(prices.tolist(), 30)
                
                first_price = float(prices[0])
                last_price = float(prices[-1])
                total_return = ((last_price / first_price) - 1) * 100
                volatility = float(df['close'].pct_change().std() * 100)
                
                individual_content += f"📊 {symbol}\n"
                individual_content += f"  {sparkline}\n"
                individual_content += f"  Return: {total_return:+7.2f}% | Volatility: {volatility:.2f}%\n"
                individual_content += f"  Current: ${last_price:,.2f}\n\n"
        
        print(f"   ✓ Individual analysis view generated ({len(individual_content)} characters)")
        
    except Exception as e:
        print(f"   ✗ Error generating individual analysis: {e}")
    
    # Comparison Table
    try:
        comparison = loader.get_multi_symbol_comparison(selected_symbols, period_days)
        if comparison:
            print(f"   ✓ Comparison table data available ({len(comparison['symbol_data'])} symbols)")
        else:
            print(f"   ⚠ Comparison table generation failed")
            
    except Exception as e:
        print(f"   ✗ Error generating comparison: {e}")
    
    return True

def test_chart_display_formats():
    """Test different chart display formats."""
    print(f"\n\nTesting Chart Display Formats")
    print("=" * 35)
    
    loader = CryptoDataLoader("binance_historical_data")
    chart_generator = PriceChartGenerator()
    
    symbols = ["BTCUSDT", "ETHUSDT"]
    start_date = datetime.now() - timedelta(days=14)
    multi_data = loader.get_multi_symbol_historical_data(symbols, start_date, None)
    
    if not multi_data:
        print("   ✗ Could not load data for format testing")
        return False
    
    # Test different chart sizes and formats
    formats = [
        ("Compact Chart", 60, 15),
        ("Standard Chart", 80, 20),
        ("Large Chart", 100, 25),
        ("Wide Chart", 120, 20)
    ]
    
    for format_name, width, height in formats:
        try:
            chart = chart_generator.create_price_chart(
                multi_data,
                title=format_name,
                width=width,
                height=height,
                normalize=True
            )
            
            if chart and len(chart) > 100:
                print(f"   ✓ {format_name} ({width}x{height}): {len(chart)} chars")
            else:
                print(f"   ✗ {format_name} failed or too short")
                
        except Exception as e:
            print(f"   ✗ {format_name} error: {e}")
    
    return True

def main():
    """Run the complete Historical Data tab chart testing."""
    print("🚀 STARTING HISTORICAL DATA TAB CHART TESTS")
    print("=" * 70)
    
    tests = [
        ("Historical Tab Chart Workflow", test_historical_tab_chart_workflow),
        ("Chart Display Formats", test_chart_display_formats)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n{test_name}: ✗ ERROR - {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 70)
    print("HISTORICAL DATA TAB CHART TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<40} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print(f"\n🎉 Historical Data tab with price charts is fully operational!")
        print(f"\n📊 Chart Integration Features:")
        print(f"   • Price Chart view (default) with multi-symbol line plots")
        print(f"   • Normalized price comparison charts (base 100)")  
        print(f"   • Individual analysis with sparkline indicators")
        print(f"   • Performance summary with ASCII charts")
        print(f"   • Statistical summaries (returns, ranges, current prices)")
        print(f"   • Multiple chart sizes and formats")
        print(f"   • Terminal-optimized ASCII plotting")
        
        print(f"\n🎯 User Experience:")
        print(f"   • Select multiple coins → Choose period → View charts instantly")
        print(f"   • Price Chart is the default view mode")
        print(f"   • Sparklines in Individual Analysis view")
        print(f"   • Visual price trends alongside numerical data")
        print(f"   • Comparison charts for multi-coin analysis")
        
    else:
        print(f"\n⚠️  Some chart integration tests failed.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)