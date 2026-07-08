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
## Phase 2 — Club Football Model + Kelly Criterion Backtesting

### Club Model
- Trained on 110,436 club matches across 42 leagues (2000-2021)
- Added Elo ratings as primary feature — mathematically derived
  win probability for every match
- Gradient Boosting classifier: 50.5% accuracy, +6.6pts over baseline

### Kelly Criterion Backtesting
- Backtested across 19,624 matches (2022-2025)
- Applied fractional Kelly Criterion position sizing
- Result: strategy not profitable due to 5.68% bookmaker margin
  and miscalibrated probability outputs
- Diagnosed root cause: model overconfident in underdog predictions
- Identified fix: Platt Scaling probability calibration
- Finding consistent with Constantinou & Fenton (2013) sports
  betting literature

### Key Learnings
- Prediction accuracy (50.5%) does not guarantee betting profitability
- Bookmaker vig of ~5-6% creates a significant hurdle for any model
- Probability calibration is essential before applying Kelly Criterion
- Negative results, when properly diagnosed, are as valuable as
  positive ones in quantitative research