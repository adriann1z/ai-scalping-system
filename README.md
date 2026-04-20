# AI Scalping System

## Overview
This project implements an AI-assisted scalping decision system designed to analyse market data and generate short-term trading signals. The system combines traditional technical analysis with a rule-based strategy engine and integrates a local large language model (via Ollama) to provide contextual reasoning and explanations for each decision.

The objective of this project is not to create a fully autonomous trading bot, but to explore how AI and machine learning techniques can support real-time financial decision-making while highlighting the limitations of LLMs in predictive trading environments.

---

## Key Features

- Real-time or simulated market data processing  
- Technical indicator computation (e.g. RSI, EMA, MACD)  
- Rule-based trading strategy engine  
- AI-assisted reasoning using Ollama (local LLM)  
- Decision output: BUY / SELL / HOLD signals  
- Explanation generation for interpretability  
- Modular system design for experimentation  

---

## System Architecture

Market Data → Feature Engineering → Strategy Engine → AI Reasoning (Ollama) → Decision Output

Components:
- Data Module – handles ingestion of market data (CSV or streaming)  
- Feature Module – computes indicators and transforms input data  
- Strategy Module – applies rule-based logic to generate signals  
- AI Module – uses Ollama to explain or contextualise decisions  
- Output Module – logs signals and evaluation results  

---

## Tech Stack

- Python  
- pandas / numpy  
- Technical analysis libraries (e.g. ta)  
- Ollama (local LLM runtime)  
- Optional: FastAPI for API layer  

---

## Project Structure

/data          Market data inputs  
/strategy      Indicator calculations and trading logic  
/ollama        LLM integration and prompt handling  
/core          Core system orchestration  
/main.py       Entry point  

---

## Getting Started

Clone the repository:
git clone https://github.com/adriann1z/ai-scalping-system.git  
cd ai-scalping-system  

Install dependencies:
pip install -r requirements.txt  

Run the system:
python main.py  

---

## How It Works

1. Market data is loaded or streamed into the system  
2. Technical indicators are calculated  
3. A rule-based engine generates an initial trading signal  
4. The signal and latest data are passed to the LLM  
5. The LLM produces an explanation or contextual insight  
6. The system outputs the signal and reasoning  

---

## Evaluation Metrics

- Signal accuracy  
- Latency (decision time)  
- Consistency of signals  
- Interpretability of AI explanations  

---

## Limitations

- LLMs are not reliable predictors of financial markets  
- This system is not intended for live trading without further validation  
- Performance depends heavily on strategy design and data quality  

---

## Applications

- Research into AI-assisted trading systems  
- Decision support tools for financial analysis  
- Experimentation with hybrid AI + rule-based architectures  
- Understanding the role of LLMs in real-time systems  

---

## Future Improvements

- Integration with live market APIs  
- Backtesting framework for strategy validation  
- Advanced ML models for signal generation  
- Multi-asset support  
- Dashboard or UI for real-time monitoring  

---

## Author

Adrian Wrezel  
Computer Science Graduate – AI & Machine Learning  
GitHub: https://github.com/adriann1z  

---

## Disclaimer

This project is for educational and research purposes only. It does not constitute financial advice, and no guarantees are made regarding profitability or performance in real trading environments.
