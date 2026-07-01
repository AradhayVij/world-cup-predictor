# World Cup 2026 Match Outcome Predictor

A machine learning web app that predicts FIFA World Cup match outcomes (Win / Draw / Loss) using 30+ years of historical match data.

## Live Demo
Run locally with `streamlit run app.py`

## Features
- Predicts match outcome with Win/Draw/Loss probabilities
- Built on 32,000+ international matches (1990–present)
- 11 engineered features including recent form, head-to-head record, shootout win rate, and tournament weight
- 3 models compared: Logistic Regression, Random Forest, Gradient Boosting
- Best model: Gradient Boosting — 54.7% accuracy (+6.2 points over majority-class baseline)

## Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Gradient Boosting Classifier)
- Streamlit (web app deployment)
- Matplotlib (feature importance visualization)

## Dataset
- results.csv — 49,000+ international match results (1872–present)
- goalscorers.csv — individual goal events
- shootouts.csv — penalty shootout outcomes
- former_names.csv — historical country name changes

## Project Structure
worldcup_predictor/
├── data/                        # Raw datasets
├── WC_predictor.ipynb           # Full ML pipeline notebook
├── app.py                       # Streamlit web app
├── world_cup_model.pkl          # Saved trained model
└── README.md

## How to Run
pip install streamlit scikit-learn pandas numpy matplotlib
streamlit run app.py

## Future Improvements
- Elo rating system to push accuracy toward 58-63%
- Kelly Criterion backtesting simulator for risk-adjusted decision making
- Integration of current squad FIFA ratings for active tournament predictions
