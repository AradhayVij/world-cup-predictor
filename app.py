import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# ─────────────────────────────
# Page Config
# ─────────────────────────────
st.set_page_config(page_title="World Cup 2026 Match Predictor", page_icon="⚽", layout="centered")

BASE_PATH = '/Users/aradhayvij/Desktop/worldcup_predictor'
DATA_PATH = f'{BASE_PATH}/data'
MODEL_PATH = f'{BASE_PATH}/world_cup_model.pkl'

# ─────────────────────────────
# Load Model + Data (cached so it doesn't reload every interaction)
# ─────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    results = pd.read_csv(f'{DATA_PATH}/results.csv')
    goalscorers = pd.read_csv(f'{DATA_PATH}/goalscorers.csv')
    shootouts = pd.read_csv(f'{DATA_PATH}/shootouts.csv')
    former_names = pd.read_csv(f'{DATA_PATH}/former_names.csv')
    h2h_lookup = pd.read_csv(f'{DATA_PATH}/h2h_lookup.csv')

    results['date'] = pd.to_datetime(results['date'])
    goalscorers['date'] = pd.to_datetime(goalscorers['date'])
    shootouts['date'] = pd.to_datetime(shootouts['date'])

    name_map = dict(zip(former_names['former'], former_names['current']))
    for col in ['home_team', 'away_team']:
        results[col] = results[col].replace(name_map)
    for col in ['home_team', 'away_team', 'team']:
        goalscorers[col] = goalscorers[col].replace(name_map)
    for col in ['home_team', 'away_team', 'winner']:
        shootouts[col] = shootouts[col].replace(name_map)

    return results, goalscorers, shootouts, h2h_lookup

model_data = load_model()
model = model_data['model']
le = model_data['label_encoder']
features = model_data['features']

results, goalscorers, shootouts, h2h_lookup = load_data()

# ─────────────────────────────
# Recompute features (same logic as the notebook)
# ─────────────────────────────
@st.cache_data
def build_features(results, goalscorers, shootouts):
    df = results[results['date'].dt.year >= 1990].copy()
    df = df.sort_values('date').reset_index(drop=True)
    df = df.dropna(subset=['home_score', 'away_score'])

    def get_result(row):
        if row['home_score'] > row['away_score']: return 'W'
        elif row['home_score'] < row['away_score']: return 'L'
        else: return 'D'
    df['result'] = df.apply(get_result, axis=1)

    df['home_advantage'] = df['neutral'].apply(lambda x: 0 if x else 1)

    def tournament_weight(t):
        t = str(t)
        if 'FIFA World Cup' in t: return 4
        elif any(k in t for k in ['UEFA','Copa América','AFC','CAF','CONCACAF']): return 3
        elif 'Friendly' in t: return 1
        else: return 2
    df['tournament_weight'] = df['tournament'].apply(tournament_weight)

    # Recent form
    team_history = {}
    home_form, away_form = [], []
    for _, row in df.iterrows():
        h, a = row['home_team'], row['away_team']
        team_history.setdefault(h, [])
        team_history.setdefault(a, [])
        home_form.append(np.mean(team_history[h][-5:]) if team_history[h] else 0)
        away_form.append(np.mean(team_history[a][-5:]) if team_history[a] else 0)
        team_history[h].append(row['home_score'])
        team_history[a].append(row['away_score'])
    df['home_form'], df['away_form'] = home_form, away_form

    # Win rate
    team_results = {}
    home_wr, away_wr = [], []
    for _, row in df.iterrows():
        h, a = row['home_team'], row['away_team']
        team_results.setdefault(h, [])
        team_results.setdefault(a, [])
        home_wr.append(np.mean(team_results[h][-5:]) if team_results[h] else 0.33)
        away_wr.append(np.mean(team_results[a][-5:]) if team_results[a] else 0.33)
        if row['result'] == 'W':
            team_results[h].append(1); team_results[a].append(0)
        elif row['result'] == 'L':
            team_results[h].append(0); team_results[a].append(1)
        else:
            team_results[h].append(0.5); team_results[a].append(0.5)
    df['home_winrate'], df['away_winrate'] = home_wr, away_wr

    # Shootout rates
    shootouts_modern = shootouts[shootouts['date'].dt.year >= 1990]
    all_teams = pd.concat([df['home_team'], df['away_team']]).unique()
    shootout_rates = {}
    for team in all_teams:
        p = shootouts_modern[(shootouts_modern['home_team']==team) | (shootouts_modern['away_team']==team)]
        shootout_rates[team] = (len(p[p['winner']==team]) / len(p)) if len(p) > 0 else 0.5

    # Penalty dependency
    goalscorers_modern = goalscorers[goalscorers['date'].dt.year >= 1990]
    penalty_map = {}
    for team, group in goalscorers_modern.groupby('team'):
        penalty_map[team] = group['penalty'].sum() / len(group) if len(group) > 0 else 0

    return df, shootout_rates, penalty_map

df, shootout_rates, penalty_map = build_features(results, goalscorers, shootouts)

# ─────────────────────────────
# H2H lookup (precomputed — fast, no recalculation)
# ─────────────────────────────
def get_h2h(home, away):
    match = h2h_lookup[(h2h_lookup['home_team'] == home) & (h2h_lookup['away_team'] == away)]
    if len(match) > 0:
        return match['h2h_win_rate'].mean()
    return 0.5

# ─────────────────────────────
# UI
# ─────────────────────────────
st.title("⚽ World Cup 2026 Match Outcome Predictor")
st.caption("Predicts Win / Draw / Loss using 30+ years of historical FIFA match data")

all_teams = sorted(pd.concat([df['home_team'], df['away_team']]).unique())

col1, col2 = st.columns(2)
with col1:
    home_team = st.selectbox("🏠 Home Team", all_teams, index=all_teams.index('Brazil') if 'Brazil' in all_teams else 0)
with col2:
    away_team = st.selectbox("✈️ Away Team", all_teams, index=all_teams.index('Argentina') if 'Argentina' in all_teams else 1)

neutral = st.checkbox("Neutral venue (World Cup matches are usually neutral)", value=True)

if st.button("🔮 Predict Outcome", type="primary"):
    if home_team == away_team:
        st.error("Please select two different teams.")
    else:
        sample = pd.DataFrame([{
            'home_advantage': 0 if neutral else 1,
            'tournament_weight': 4,
            'home_form': df[df['home_team']==home_team]['home_form'].mean(),
            'away_form': df[df['away_team']==away_team]['away_form'].mean(),
            'home_winrate': df[df['home_team']==home_team]['home_winrate'].mean(),
            'away_winrate': df[df['away_team']==away_team]['away_winrate'].mean(),
            'h2h_win_rate': get_h2h(home_team, away_team),
            'home_shootout_rate': shootout_rates.get(home_team, 0.5),
            'away_shootout_rate': shootout_rates.get(away_team, 0.5),
            'home_penalty_rate': penalty_map.get(home_team, 0),
            'away_penalty_rate': penalty_map.get(away_team, 0),
        }])[features].fillna(0.5)

        pred_encoded = model.predict(sample)[0]
        pred_proba = model.predict_proba(sample)[0]
        pred_label = le.inverse_transform([pred_encoded])[0]

        label_map = {'W': f'{home_team} Win', 'D': 'Draw', 'L': f'{away_team} Win'}

        st.subheader(f"Prediction: {label_map[pred_label]}")

        proba_df = pd.DataFrame({
            'Outcome': [label_map[c] for c in le.classes_],
            'Probability': pred_proba
        }).sort_values('Probability', ascending=False)

        st.bar_chart(proba_df.set_index('Outcome'))

        for _, row in proba_df.iterrows():
            st.write(f"**{row['Outcome']}**: {row['Probability']:.1%}")

st.divider()
st.caption(f"Model: {type(model).__name__} | Trained on {len(df):,} matches (1990–present)")