# 🖱️ Mouse Usage Guide for Crypto Dashboard

Mouse support is **fully enabled** in the cryptocurrency dashboard! You can now interact with all elements using your mouse in addition to keyboard navigation.

## 🎯 Basic Mouse Operations

### Tab Navigation
- **Click tab headers** at the top to instantly switch between:
  - **Market Overview** - Real-time market data and statistics
  - **Symbol Details** - Detailed analysis of individual cryptocurrencies
  - **Search** - Find and filter cryptocurrencies
  - **Historical Data** - Multi-coin price charts and analysis
  - **About** - Dashboard information and help

### Button Interactions
All buttons in the dashboard are fully clickable:

**Market Overview Tab:**
- Click refresh/update buttons for latest data
- Click navigation controls for table browsing

**Symbol Details Tab:**
- Click symbol selection buttons
- Click analysis action buttons

**Search Tab:**
- Click "Search" button to find cryptocurrencies
- Click filter and sort buttons
- Click result items to select them

**Historical Data Tab:**
- **"Add" button** - Add symbols to your selection
- **"Compare" button** - Generate multi-coin analysis
- **"Clear All" button** - Reset symbol selection
- **Quick selection buttons**:
  - "Top 5" - Select top 5 cryptocurrencies
  - "Major" - Select major cryptocurrencies
  - "DeFi" - Select DeFi tokens
  - "Layer 1" - Select Layer 1 blockchain tokens

### Input Fields
- **Click anywhere in input fields** to focus them
- Cursor will appear and you can type normally
- Press Enter or click submit buttons to process input
- Examples:
  - Symbol search boxes
  - Symbol addition fields
  - Filter input fields

### Dropdown Menus
- **Click dropdown arrows** (▼) to open option lists
- **Click any option** to select it
- Menu will close automatically after selection
- Examples:
  - Period selection: 7d, 30d, 90d, 1y, All
  - View mode selection: Price Chart, Individual, Comparison, Rankings

### Scrolling
Use **mouse wheel** to scroll through:
- Long market data tables
- Price chart content
- Symbol lists and analysis results
- Any content that extends beyond the visible area

## 📊 Tab-Specific Mouse Features

### Market Overview Tab
- **Click column headers** to sort data (if sorting is enabled)
- **Scroll through tables** to see all gainers, losers, and volume leaders
- **Click symbol names** for quick details (if implemented)
- **Mouse over statistics** for detailed information

### Historical Data Tab (Main Feature)
This tab has the most mouse interaction features:

**Symbol Selection:**
- **Click in "Add Symbol" field** → Type symbol → Press Enter or click "Add"
- **Click quick selection buttons** for instant multi-selection:
  ```
  [Top 5] [Major] [DeFi] [Layer 1]
  ```

**Configuration Options:**
- **Click "Period" dropdown** → Select timeframe (7d, 30d, 90d, 1y, All)
- **Click "View Mode" dropdown** → Select analysis type:
  - **Price Chart** - Visual line plots of price movements
  - **Individual** - Detailed analysis of each symbol with sparklines
  - **Comparison** - Side-by-side performance comparison
  - **Rankings** - Performance rankings by different metrics

**Analysis Generation:**
- **Click "Compare" button** to generate analysis with selected symbols and settings
- Results update automatically in the main content area

**Content Interaction:**
- **Scroll through price charts** and analysis results
- **View sparkline charts** in Individual mode
- **Browse performance rankings** in Rankings mode

### Search Tab
- **Click search input field** to focus
- **Click filter options** to enable/disable filters
- **Click search results** to view or select cryptocurrencies
- **Use mouse wheel** to scroll through long result lists

## 💡 Mouse Usage Tips

### Best Practices
1. **Combine mouse and keyboard**: Use mouse for navigation, keyboard for fast typing
2. **Click button centers**: Click directly on button text for best results
3. **Double-click for quick actions**: Some elements may support double-click
4. **Hover for information**: Some elements show tooltips on mouse hover
5. **Right-click for context**: May show context menus (depending on element)

### Workflow Examples

**Quick Multi-Coin Analysis:**
1. Click "Historical Data" tab
2. Click "Top 5" quick selection button
3. Click "Period" dropdown → Select "30d"
4. Click "View Mode" dropdown → Select "Price Chart"
5. Click "Compare" button
6. Scroll through results with mouse wheel

**Custom Symbol Selection:**
1. Click "Historical Data" tab
2. Click in "Add Symbol" field
3. Type "BTC" → Click "Add" (or press Enter)
4. Click in field again → Type "ETH" → Click "Add"
5. Click in field again → Type "SOL" → Click "Add"
6. Click "Compare" button
7. View results and scroll as needed

**Market Overview Browsing:**
1. Click "Market Overview" tab
2. Scroll through top gainers table
3. Scroll through top losers table
4. Check volume leaders
5. View market statistics

## 🔧 Technical Details

### Supported Mouse Events
- **Left Click**: Primary interaction (buttons, inputs, tabs)
- **Mouse Wheel**: Scrolling content up/down
- **Mouse Movement**: Hover effects and focus changes
- **Right Click**: Context menus (where implemented)

### Terminal Compatibility
Mouse support works in most modern terminals:
- ✅ **Windows Terminal**
- ✅ **iTerm2** (macOS)
- ✅ **GNOME Terminal** (Linux)
- ✅ **Terminal.app** (macOS)
- ✅ **Konsole** (KDE)
- ✅ **VS Code integrated terminal**
- ✅ **Hyper terminal**

### Troubleshooting Mouse Issues

**Mouse clicks not working:**
- Ensure your terminal supports mouse events
- Try clicking directly on button text/center
- Check that the dashboard window has focus

**Scrolling not working:**
- Use mouse wheel over scrollable content areas
- Alternative: Use Page Up/Page Down keys
- Try arrow keys for navigation

**Dropdown menus not opening:**
- Click directly on the dropdown arrow (▼)
- Ensure dropdown has focus before clicking
- Try Tab key to navigate to dropdown first

**Input fields not focusing:**
- Click directly inside the input field area
- Look for cursor appearance after clicking
- Try Tab key navigation if clicking fails

## 🚀 Getting Started with Mouse

1. **Launch the dashboard:**
   ```bash
   python crypto_dashboard.py
   ```

2. **Try basic mouse interactions:**
   - Click different tab headers
   - Click a few buttons
   - Click in an input field and type

3. **Explore the Historical Data tab:**
   - It has the most mouse features
   - Try the quick selection buttons
   - Generate some charts and scroll through them

4. **Experiment with combinations:**
   - Use mouse for navigation, keyboard for typing
   - Try different dropdown combinations
   - Scroll through various content areas

## 📈 Advanced Mouse Features

### Multi-Symbol Selection Workflow
The Historical Data tab supports sophisticated mouse-driven workflows:

1. **Quick Selection** → Click preset buttons for instant symbol groups
2. **Custom Selection** → Click in input field, type symbols, click Add repeatedly
3. **Configuration** → Click dropdowns to set period and view mode
4. **Analysis** → Click Compare to generate charts and analysis
5. **Exploration** → Scroll through results, try different view modes

### Chart Interaction
- **Scroll through ASCII price charts** generated by the system
- **View sparkline indicators** in Individual mode
- **Browse statistical summaries** with mouse wheel
- **Compare multiple time periods** by changing dropdown settings

---

**🎉 The dashboard is now fully mouse-enabled!** 

All interactive elements support mouse clicks, making the dashboard more intuitive and faster to use. Combine mouse navigation with keyboard input for the best experience.

**Questions or issues?** The mouse support is built on Textual's robust event system and should work reliably across different terminals and operating systems.