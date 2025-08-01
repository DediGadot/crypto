#!/usr/bin/env python3
"""Final test run to verify all fixes"""
import subprocess
import sys

result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', 'tests', '-v'], 
                       capture_output=True, text=True)

# Print last 30 lines of output
lines = result.stderr.split('\n')
print('\n'.join(lines[-30:]))

# Check if tests passed
if "OK" in lines[-2]:
    print("\n✅ ALL TESTS PASSED!")
else:
    print(f"\n❌ Tests failed: {lines[-2]}")