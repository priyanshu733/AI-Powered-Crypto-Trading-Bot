import os
import uvicorn
from fastapi import FastAPI, HTTPException
from binance.client import Client
from binance.exceptions import BinanceAPIException
import google.generativeai as genai
from dotenv import load_dotenv
import pandas as pd
import colorama
from colorama import Fore

# Initialize colorama for colored console output
colorama.init(autoreset=True)

# --- Environment Variable Loading ---
# Load API keys from a .env file for security
load_dotenv()
BINANCE_API_KEY = os.getenv("BINANCE_API_KEY")
BINANCE_API_SECRET = os.getenv("BINANCE_API_SECRET")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# --- Configuration ---
USE_TESTNET = True  # ✅ Change to False for live trading

# --- FastAPI App Initialization ---
app = FastAPI(
    title="Gemini Trading Signal API",
    description="An API that uses Google's Gemini model to generate trading signals based on Binance market data.",
    version="1.0.0",
)

# --- Global Clients ---
# These will be initialized on startup
binance_client: Client = None
gemini_model = None

# --- FastAPI Startup Event ---
@app.on_event("startup")
async def startup_event():
    """
    This function is executed when the FastAPI application starts.
    It initializes the Binance client and the Gemini model.
    """
    global binance_client, gemini_model
    print(Fore.CYAN + "--- Initializing Services ---")

    # --- Initialize Binance Client ---
    binance_client = Client(api_key=BINANCE_API_KEY, api_secret=BINANCE_API_SECRET)
    if USE_TESTNET:
        binance_client.API_URL = 'https://testnet.binance.vision/api'
        print(Fore.YELLOW + "[Binance] Connected to TESTNET ✅")
    else:
        print(Fore.GREEN + "[Binance] Connected to LIVE Binance ⚠️")

    # --- Configure Gemini ---
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        # Directly initialize the gemini-2.5-flash model
        gemini_model = genai.GenerativeModel("gemini-2.5-flash")
        print(Fore.GREEN + "[Gemini] Using gemini-2.5-flash ✅")
    except Exception as e:
        # Handle potential errors during initialization, such as an invalid API key
        print(Fore.RED + f"[Gemini Error] Failed to initialize Gemini model: {e}")
        gemini_model = None # Ensure model is None if initialization fails

    print(Fore.CYAN + "--- Initialization Complete ---")


# --- Binance Data Functions ---
def get_klines(symbol: str, interval: str, limit: int):
    """
    Fetches Kline (candlestick) data from Binance.
    - symbol: The trading pair (e.g., 'BTCUSDT').
    - interval: The candlestick interval (e.g., Client.KLINE_INTERVAL_1HOUR).
    - limit: The number of candlesticks to retrieve.
    """
    try:
        candles = binance_client.get_klines(symbol=symbol, interval=interval, limit=limit)
        # Create a pandas DataFrame for easier manipulation
        df = pd.DataFrame(candles, columns=[
            'time', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_asset_volume', 'num_trades',
            'taker_buy_base', 'taker_buy_quote', 'ignore'
        ])
        # Ensure the 'close' price is a numeric type for calculations
        df['close'] = pd.to_numeric(df['close'])
        return df
    except BinanceAPIException as e:
        # Raise an HTTPException to be caught by FastAPI for a clean API error response
        print(Fore.RED + f"[Binance Error] {e}")
        raise HTTPException(status_code=500, detail=f"Binance API Error: {e}")


def calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
    """
    Calculates the Relative Strength Index (RSI).
    - prices: A pandas Series of closing prices.
    - period: The look-back period for the RSI calculation.
    """
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    
    avg_gain = gain.rolling(window=period, min_periods=1).mean()
    avg_loss = loss.rolling(window=period, min_periods=1).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates technical indicators and adds them to the DataFrame.
    - df: The DataFrame containing market data.
    """
    df['SMA'] = df['close'].rolling(window=14).mean()
    df['RSI'] = calculate_rsi(df['close'])
    return df

# --- Trade Execution ---
def execute_trade(symbol: str, side: str, quantity: float):
    """
    Executes a trade on the Binance exchange.

    - symbol: The trading pair (e.g., 'BTCUSDT').
    - side: 'BUY' or 'SELL'.
    - quantity: The amount of the base asset to trade.
    """
    try:
        print(Fore.CYAN + f"--- ATTEMPTING TRADE ---")
        print(f"Symbol: {symbol}, Side: {side}, Quantity: {quantity:.6f}") # Log with more precision

        # Map our simple 'BUY'/'SELL' string to the required Binance constants
        order_side = Client.SIDE_BUY if side.upper() == 'BUY' else Client.SIDE_SELL

        # Create a MARKET order. This executes the trade immediately at the best current price.
        order = binance_client.create_order(
            symbol=symbol,
            side=order_side,
            type=Client.ORDER_TYPE_MARKET,
            quantity=quantity
        )

        print(Fore.GREEN + "--- ✅ TRADE EXECUTED SUCCESSFULLY ---")
        print(order)
        return order

    except BinanceAPIException as e:
        print(Fore.RED + f"--- ❌ TRADE EXECUTION FAILED ---")
        print(f"Binance API Exception: {e}")
        # Return the error message in a structured way
        return {"error": True, "message": str(e)}
        
    except Exception as e:
        print(Fore.RED + f"--- ❌ AN UNEXPECTED ERROR OCCURRED ---")
        print(f"Error: {e}")
        return {"error": True, "message": f"An unexpected error occurred: {e}"}
    


# --- AI Decision Making ---
async def llm_decide_signal(price: float, sma: float, rsi: float):
    """
    Uses the Gemini model to decide on a trading signal based on indicators.
    - price: The current price of the asset.
    - sma: The Simple Moving Average.
    - rsi: The Relative Strength Index.
    """
    # A clear, structured prompt for the AI
    prompt = f"""
    You are a crypto market analyst, not a financial advisor. Your role is to interpret technical indicators.
    Based on the following data for BTCUSDT, provide a trading signal.

    Current Indicators:
    - Price: {price:.2f}
    - 14-period SMA: {sma:.2f}
    - 14-period RSI: {rsi:.2f}

    Decision Rules:
    - BUY: If there is clear upward momentum (e.g., price is above SMA, RSI is trending up but not extremely overbought).
    - SELL: If there is clear downward momentum (e.g., price is below SMA, RSI is trending down but not extremely oversold).
    - HOLD: If the signals are mixed, unclear, or the market appears to be consolidating.

    Provide your response in the following strict format, with no extra text:
    SIGNAL: <BUY/SELL/HOLD>
    REASON: <A very short, concise reason for your decision based on the provided RSI and SMA values.>
    """

    if not gemini_model:
        raise HTTPException(status_code=503, detail="Gemini model is not available.")

    try:
        # Asynchronously generate content from the model
        response = await gemini_model.generate_content_async(prompt)
        
        # Safely access the response text
        if (response.candidates and
            response.candidates[0].content.parts and
            hasattr(response.candidates[0].content.parts[0], "text")):
            
            text_output = response.candidates[0].content.parts[0].text.strip()
            
            # Parse the structured output from the model
            signal = "HOLD"  # Default value
            reason = "No reasoning provided." # Default value
            for line in text_output.split('\n'):
                if line.upper().startswith("SIGNAL:"):
                    signal = line.split(":", 1)[1].strip().upper()
                elif line.upper().startswith("REASON:"):
                    reason = line.split(":", 1)[1].strip()
            
            return signal, reason
        else:
            # Handle cases where the AI gives an empty or malformed response
            print(Fore.YELLOW + "[Gemini Warning] No valid output. Full response:")
            print(response)
            return "HOLD", "AI returned no valid output."

    except Exception as e:
        print(Fore.RED + f"[Gemini Error] {e}")
        raise HTTPException(status_code=500, detail=f"Gemini API Error: {e}")


# --- API Endpoint ---
@app.get("/signal/{symbol}")
async def check_signals(symbol: str, interval: str = '1h', limit: int = 100):
    """
    The main API endpoint to get a trading signal AND execute a trade on the testnet.
    """
    interval_map = {
        '1m': Client.KLINE_INTERVAL_1MINUTE, '5m': Client.KLINE_INTERVAL_5MINUTE,
        '1h': Client.KLINE_INTERVAL_1HOUR, '4h': Client.KLINE_INTERVAL_4HOUR,
        '1d': Client.KLINE_INTERVAL_1DAY,
    }
    binance_interval = interval_map.get(interval.lower())
    if not binance_interval:
        raise HTTPException(status_code=400, detail=f"Invalid interval. Use one of: {', '.join(interval_map.keys())}")

    # 1. Fetch Data
    df = get_klines(symbol.upper(), binance_interval, limit)
    if df is None or df.empty:
        raise HTTPException(status_code=404, detail="Could not fetch market data.")

    # 2. Calculate Indicators
    df = calculate_indicators(df)
    if pd.isna(df['RSI'].iloc[-1]) or pd.isna(df['SMA'].iloc[-1]):
        raise HTTPException(status_code=400, detail="Not enough data to calculate indicators. Try a larger limit.")

    last_rsi = df['RSI'].iloc[-1]
    last_sma = df['SMA'].iloc[-1]
    last_price = df['close'].iloc[-1]

    # 3. Get AI Decision
    decision, reasoning = await llm_decide_signal(last_price, last_sma, last_rsi)

    # --- NEW: TRADE EXECUTION LOGIC ---
    trade_details = None
    trade_status = "No Trade Executed"

    if decision in ["BUY", "SELL"]:
        # --- Basic Risk Management ---
        # Define how much USDT (quote currency) you want to risk per trade.
        usdt_to_risk = 20.0  # Risking $20 of testnet USDT

        # Calculate the quantity of the base asset to trade
        # For BTCUSDT, this will be 20 / (price of BTC)
        trade_quantity = usdt_to_risk / last_price

        # IMPORTANT: Binance has precision rules for each symbol.
        # We need to format the quantity correctly. For now, we'll round.
        # A more robust solution would fetch these rules from the exchange info endpoint.
        # Let's round to 5 decimal places for BTCUSDT, which is generally safe.
        formatted_quantity = round(trade_quantity, 5)
        
        # Execute the trade
        trade_result = execute_trade(
            symbol=symbol.upper(),
            side=decision,
            quantity=formatted_quantity
        )
        
        # Update status and details for the final response
        if trade_result and not trade_result.get('error'):
             trade_status = "Trade Executed Successfully"
             trade_details = trade_result
        else:
             trade_status = "Trade Failed to Execute"
             trade_details = trade_result # This will contain the error message

    # --- END OF NEW LOGIC ---

    # 4. Format and Return Response
    response_data = {
        "symbol": symbol.upper(),
        "price": f"{last_price:.2f}",
        "rsi": f"{last_rsi:.2f}",
        "sma": f"{last_sma:.2f}",
        "signal": decision,
        "reason": reasoning,
        "trade_status": trade_status,
        "trade_details": trade_details
    }

    # Log the decision to the console
    signal_colored = Fore.YELLOW + decision
    if decision == "BUY": signal_colored = Fore.GREEN + decision
    elif decision == "SELL": signal_colored = Fore.RED + decision
    print(f"Generated Signal for {symbol.upper()}: {signal_colored} | Reason: {reasoning}")

    return response_data


# --- Main Execution ---
if __name__ == "__main__":
    # This block allows running the app directly with `python your_script_name.py`
    # Use `uvicorn.run` to start the server.
    # `reload=True` automatically restarts the server when you make code changes.
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
