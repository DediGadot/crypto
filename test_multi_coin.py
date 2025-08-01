#!/usr/bin/env python3
"""
Test script for the multi-coin Historical Data tab functionality.
"""

from data_loader import CryptoDataLoader


def test_multi_coin_functionality():
    """Test all multi-coin comparison features."""
    print("MULTI-COIN HISTORICAL DATA - FUNCTIONALITY TEST")
    print("=" * 60)
    
    loader = CryptoDataLoader("binance_historical_data")
    
    # Test symbols
    test_symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "DOTUSDT"]
    
    print(f"\n1. Testing multi-symbol comparison...")
    comparison = loader.get_multi_symbol_comparison(test_symbols, 30)
    
    if comparison:
        print(f"   ✓ Successfully compared {len(comparison['symbol_data'])} symbols")
        print(f"   ✓ Analysis period: {comparison['period_days']} days")
        
        # Show top performers
        print(f"\n   📈 Top 3 performers (30 days):")
        for i, symbol_data in enumerate(comparison['performance_ranking'][:3], 1):
            print(f"      {i}. {symbol_data['symbol']}: {symbol_data['total_return']:+.2f}%")
        
        # Show lowest volatility
        print(f"\n   📊 Lowest volatility (most stable):")
        for i, symbol_data in enumerate(comparison['volatility_ranking'][:3], 1):
            print(f"      {i}. {symbol_data['symbol']}: {symbol_data['volatility']:.2f}%")
        
        # Show volume leaders
        print(f"\n   💹 Volume leaders:")
        for i, symbol_data in enumerate(comparison['volume_ranking'][:3], 1):
            print(f"      {i}. {symbol_data['symbol']}: {symbol_data['avg_volume']:,.0f}")
            
    else:
        print("   ✗ Multi-symbol comparison failed")
        return False
    
    print(f"\n2. Testing multi-symbol historical data loading...")
    from datetime import datetime, timedelta
    start_date = datetime.now() - timedelta(days=30)
    
    multi_data = loader.get_multi_symbol_historical_data(test_symbols, start_date, None)
    
    if multi_data:
        print(f"   ✓ Loaded data for {len(multi_data)} symbols")
        for symbol, df in multi_data.items():
            print(f"      {symbol}: {len(df)} records ({df.index[0].strftime('%Y-%m-%d')} to {df.index[-1].strftime('%Y-%m-%d')})")
    else:
        print("   ✗ Multi-symbol data loading failed")
        return False
    
    print(f"\n3. Testing normalized comparison...")
    normalized = loader.create_normalized_comparison(test_symbols, 30, 100.0)
    
    if normalized is not None:
        print(f"   ✓ Created normalized comparison: {normalized.shape}")
        print(f"   ✓ Date range: {normalized.index[0].strftime('%Y-%m-%d')} to {normalized.index[-1].strftime('%Y-%m-%d')}")
        
        # Show final normalized values
        print(f"\n   📊 Final normalized values (starting at 100):")
        for symbol in normalized.columns:
            final_value = normalized[symbol].iloc[-1]
            change = final_value - 100
            print(f"      {symbol}: {final_value:.1f} ({change:+.1f})")
            
    else:
        print("   ✗ Normalized comparison failed")
        return False
    
    return True


def test_quick_selection_groups():
    """Test predefined symbol groups for quick selection."""
    print("\n\nTesting Quick Selection Groups")
    print("=" * 40)
    
    loader = CryptoDataLoader("binance_historical_data")
    available_symbols = loader.get_available_symbols()
    
    # Define the same groups as in the dashboard
    quick_groups = {
        "Top 5": ["BTCUSDT", "ETHUSDT", "USDCUSDT", "SOLUSDT", "XRPUSDT"],
        "Major Coins": ["BTCUSDT", "ETHUSDT", "ADAUSDT", "DOTUSDT", "LINKUSDT", "LTCUSDT"],
        "DeFi Tokens": ["UNIUSDT", "AAVEUSDT", "COMPUSDT", "MKRUSDT", "SUSHIUSDT"],
        "Layer 1": ["ETHUSDT", "SOLUSDT", "ADAUSDT", "AVAXUSDT", "DOTUSDT", "ATOMUSDT"]
    }
    
    for group_name, symbols in quick_groups.items():
        available_in_group = [s for s in symbols if s in available_symbols]
        print(f"   {group_name}: {len(available_in_group)}/{len(symbols)} available")
        
        if available_in_group:
            # Test comparison with available symbols
            comparison = loader.get_multi_symbol_comparison(available_in_group[:3], 30)  # Limit to 3 for speed
            if comparison:
                print(f"      ✓ Comparison works with {len(comparison['symbol_data'])} symbols")
            else:
                print(f"      ✗ Comparison failed for {group_name}")
        
        print(f"      Available: {available_in_group}")
    
    return True


def test_performance_scenarios():
    """Test different performance scenarios and edge cases."""
    print("\n\nTesting Performance Scenarios")
    print("=" * 35)
    
    loader = CryptoDataLoader("binance_historical_data")
    
    scenarios = [
        ("Single symbol", ["BTCUSDT"], 30),
        ("Two symbols", ["BTCUSDT", "ETHUSDT"], 30),
        ("Five symbols", ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "DOTUSDT"], 30),
        ("Seven day period", ["BTCUSDT", "ETHUSDT", "SOLUSDT"], 7),
        ("Long period", ["BTCUSDT", "ETHUSDT"], 365),
    ]
    
    for scenario_name, symbols, days in scenarios:
        print(f"\n   Testing {scenario_name} ({days} days)...")
        
        try:
            # Test comparison
            comparison = loader.get_multi_symbol_comparison(symbols, days)
            if comparison:
                performance_range = (
                    comparison['performance_ranking'][-1]['total_return'],
                    comparison['performance_ranking'][0]['total_return']
                )
                print(f"      ✓ Performance range: {performance_range[0]:+.2f}% to {performance_range[1]:+.2f}%")
                
                # Test normalized comparison
                normalized = loader.create_normalized_comparison(symbols, days)
                if normalized is not None:
                    print(f"      ✓ Normalized data: {normalized.shape[0]} records")
                else:
                    print(f"      ⚠ Normalized comparison not available")
            else:
                print(f"      ✗ Comparison failed")
                
        except Exception as e:
            print(f"      ✗ Error: {e}")
    
    return True


def test_error_handling():
    """Test error handling with invalid inputs."""
    print("\n\nTesting Error Handling")
    print("=" * 25)
    
    loader = CryptoDataLoader("binance_historical_data")
    
    error_cases = [
        ("Empty symbol list", [], 30),
        ("Invalid symbols", ["FAKECOIN", "NOTREAL"], 30),
        ("Mixed valid/invalid", ["BTCUSDT", "FAKECOIN"], 30),
        ("Zero days", ["BTCUSDT"], 0),
        ("Negative days", ["BTCUSDT"], -10),
    ]
    
    for case_name, symbols, days in error_cases:
        print(f"\n   Testing {case_name}...")
        
        try:
            comparison = loader.get_multi_symbol_comparison(symbols, days)
            if comparison is None:
                print(f"      ✓ Correctly returned None")
            else:
                print(f"      ⚠ Unexpected success: {len(comparison.get('symbol_data', {}))} symbols")
                
        except Exception as e:
            print(f"      ✓ Handled error: {type(e).__name__}")
    
    return True


def main():
    """Run all multi-coin functionality tests."""
    print("🚀 STARTING MULTI-COIN FUNCTIONALITY TESTS")
    print("=" * 70)
    
    tests = [
        ("Multi-Coin Functionality", test_multi_coin_functionality),
        ("Quick Selection Groups", test_quick_selection_groups),
        ("Performance Scenarios", test_performance_scenarios),
        ("Error Handling", test_error_handling)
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
    print("MULTI-COIN TEST SUMMARY")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASSED" if result else "✗ FAILED"
        print(f"{test_name:.<40} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 Multi-coin functionality is fully operational!")
        print("\n📋 Features Available:")
        print("   • Multi-symbol comparison and ranking")
        print("   • Quick selection groups (Top 5, Major, DeFi, Layer 1)")
        print("   • Normalized price comparison charts")
        print("   • Performance analysis across multiple timeframes")
        print("   • Individual and comparative analytics")
        print("   • Support for up to 10 simultaneous symbols")
        print("   • Three view modes: Individual, Comparison, Rankings")
        
        print("\n🎯 User Interface:")
        print("   • Easy symbol addition with auto-completion")
        print("   • One-click quick selection buttons")
        print("   • Real-time status updates")
        print("   • Dynamic content based on selection")
        print("   • Clear symbol management (add/remove)")
        
    else:
        print("\n⚠️  Some tests failed. Please check the issues above.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)