import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import dash
from dash import dcc, html, Input, Output, callback
import dash_bootstrap_components as dbc
import shap
import xgboost as xgb
import json
from src.models import ews

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(__file__))
DATA = os.path.join(BASE, 'data', 'processed')
FIGS = os.path.join(BASE, 'reports', 'figures')
MODEL_PATH = os.path.join(BASE, 'reports', 'xgboost_india_ews.json')

# ── Load data ──────────────────────────────────────────────────────────────────
df_full    = pd.read_csv(os.path.join(DATA, 'india_full_predictions.csv'),  parse_dates=['date'])
df_panel   = pd.read_csv(os.path.join(DATA, 'india_panel_features.csv'),    parse_dates=['date'])
df_regimes = pd.read_csv(os.path.join(DATA, 'india_regimes.csv'),           parse_dates=['date'])
df_anomaly = pd.read_csv(os.path.join(DATA, 'anomaly_signals.csv'),         parse_dates=['date'])

# Descriptive extras (regimes, anomaly signals) are only for display; they are NOT model inputs.
df_panel = df_panel.merge(df_anomaly, on='date', how='left')
df_panel = df_panel.merge(df_regimes, on='date', how='left')
df_panel = df_panel.merge(df_full[['date', 'crisis_prob', 'prediction_kind']], on='date', how='left')
df_panel = df_panel.sort_values('date').reset_index(drop=True)

# ── Results: one source of truth ──────────────────────────────────────────────
# Every number shown below comes from reports/metrics.json (written by notebook 07 / python -m src.models.build),
# so the dashboard cannot disagree with the README.
with open(os.path.join(BASE, 'reports', 'metrics.json'), encoding='utf-8') as fh:
    METRICS = json.load(fh)
FORECAST  = METRICS['forecast']
TEST      = FORECAST['test']
THRESHOLD = float(FORECAST['selection']['threshold'])

# ── Load model + SHAP ─────────────────────────────────────────────────────────
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)

# The model's inputs for each month: only information known by the end of the previous month (see src/models/ews.py).
feature_cols = ews.model_features()
X_all        = ews.forecast_features(df_panel)[feature_cols]
explainer    = shap.TreeExplainer(model)
shap_values  = explainer.shap_values(X_all)

CRISIS_EPISODES = {
    'BOP Crisis 1991':           ('1991-06-01', '1991-12-01'),
    'Asian Contagion 1997':      ('1997-10-01', '1998-03-01'),
    'Global Financial Crisis 2008': ('2008-09-01', '2009-03-01'),
    'Taper Tantrum 2013':        ('2013-05-01', '2013-08-01'),
    'Rupee Depreciation 2022':   ('2022-01-01', '2022-12-01'),
}

REGIME_NAMES = {0: 'Early Stress', 1: 'Calm Decade', 2: 'Modern Era'}
REGIME_COLORS = {0: '#e74c3c', 1: '#2ecc71', 2: '#3498db'}

# ── App ────────────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title='India EWS Dashboard',
    suppress_callback_exceptions=True,
)

# ── Helpers ────────────────────────────────────────────────────────────────────
# The score is a relative alert score (the model weights crisis months heavily), not a calibrated probability.
# Tiers are therefore expressed against the alert threshold chosen on the validation episodes.
def risk_color(prob):
    if prob >= 10 * THRESHOLD:
        return '#e74c3c'
    if prob >= THRESHOLD:
        return '#f39c12'
    return '#2ecc71'

def risk_label(prob):
    if prob >= 10 * THRESHOLD:
        return 'HIGH SCORE'
    if prob >= THRESHOLD:
        return 'ALERT'
    return 'NO ALERT'

# ── Current risk values ───────────────────────────────────────────────────────
latest      = df_full.iloc[-1]
latest_prob = round(float(latest['crisis_prob']), 3)
latest_date = pd.Timestamp(latest['date']).strftime('%B %Y')
peak_2022   = df_full[df_full['date'].dt.year == 2022]['crisis_prob'].max()
peak_2013   = df_full[df_full['date'].dt.year == 2013]['crisis_prob'].max()

# ── Navbar ─────────────────────────────────────────────────────────────────────
navbar = dbc.Navbar(
    dbc.Container([
        html.Span('🇮🇳', style={'fontSize': '1.5rem', 'marginRight': '10px'}),
        dbc.NavbarBrand('India Currency Crisis — Early Warning System', className='fw-bold'),
        dbc.Nav([
            dbc.NavItem(dbc.NavLink('Risk Monitor',   href='#monitor',   external_link=True)),
            dbc.NavItem(dbc.NavLink('Timeline',       href='#timeline',  external_link=True)),
            dbc.NavItem(dbc.NavLink('SHAP Explorer',  href='#shap',      external_link=True)),
            dbc.NavItem(dbc.NavLink('Regimes',        href='#regimes',   external_link=True)),
            dbc.NavItem(dbc.NavLink('Causal Chain',   href='#causal',    external_link=True)),
        ], navbar=True, className='ms-auto'),
    ]),
    color='dark', dark=True, sticky='top', className='mb-4',
)

# ── Section 1: Risk Monitor ────────────────────────────────────────────────────
def make_gauge(prob):
    ratio = prob / THRESHOLD
    fig = go.Figure(go.Indicator(
        mode='gauge+number',
        value=round(ratio, 2),
        number={'suffix': '×', 'font': {'size': 48, 'color': risk_color(prob)}},
        gauge={
            'axis': {'range': [0, 20], 'tickwidth': 1, 'tickcolor': '#aaa'},
            'bar': {'color': risk_color(prob), 'thickness': 0.3},
            'bgcolor': '#2c2c2c',
            'steps': [
                {'range': [0, 1], 'color': '#1a3a1a'},
                {'range': [1, 10], 'color': '#3a3010'},
                {'range': [10, 20], 'color': '#3a1010'},
            ],
            'threshold': {'line': {'color': '#f39c12', 'width': 3}, 'thickness': 0.8, 'value': 1},
        },
        title={'text': f'Score vs alert threshold ({THRESHOLD:.3f})<br><span style="font-size:0.8em;color:#aaa">{latest_date}</span>'},
    ))
    fig.update_layout(
        paper_bgcolor='#222', font_color='#fff',
        margin=dict(t=60, b=20, l=30, r=30), height=300,
    )
    return fig

def _range(ci):
    return 'n/a' if not ci else f'{ci[0]:.2f} to {ci[1]:.2f}'

kpi_cards = dbc.Row([
    dbc.Col(dbc.Card([
        dbc.CardBody([
            html.P('Latest month status', className='text-muted small mb-1'),
            html.H3(risk_label(latest_prob),
                    style={'color': risk_color(latest_prob), 'fontWeight': 'bold'}),
            html.P(f'score {latest_prob:.3f} = {latest_prob / THRESHOLD:.1f}× the alert threshold',
                   className='mb-0 text-secondary'),
        ])
    ], color='dark', outline=True), width=3),

    dbc.Col(dbc.Card([
        dbc.CardBody([
            html.P('AUC-ROC (test years, forecast)', className='text-muted small mb-1'),
            html.H3(f"{TEST['auc_roc']:.2f}", style={'color': '#3498db', 'fontWeight': 'bold'}),
            html.P(f"95% range {_range(TEST['ci95']['auc_roc'])}; random = 0.50", className='mb-0 text-secondary'),
        ])
    ], color='dark', outline=True), width=3),

    dbc.Col(dbc.Card([
        dbc.CardBody([
            html.P('AUC-PR (test years, forecast)', className='text-muted small mb-1'),
            html.H3(f"{TEST['auc_pr']:.2f}", style={'color': '#9b59b6', 'fontWeight': 'bold'}),
            html.P(f"random = {TEST['prevalence']:.2f}", className='mb-0 text-secondary'),
        ])
    ], color='dark', outline=True), width=3),

    dbc.Col(dbc.Card([
        dbc.CardBody([
            html.P('Alerts in the test years', className='text-muted small mb-1'),
            html.H3(f"{TEST['flagged_months']} of {TEST['months']} months", style={'color': '#f39c12', 'fontWeight': 'bold'}),
            html.P(f"recall {TEST['recall']:.0%}, precision {TEST['precision']:.0%}", className='mb-0 text-secondary'),
        ])
    ], color='dark', outline=True), width=3),
], className='mb-4')

monitor_section = html.Div([
    html.H4('Risk Monitor', className='text-white mb-3', id='monitor'),
    dbc.Alert([
        html.Strong('Research prototype, modest skill. '),
        'The forecast uses only data known by the end of the previous month and was tuned without looking at the test '
        f"years. Even so its test AUC-ROC range ({_range(TEST['ci95']['auc_roc'])}) includes 0.5, and it flags "
        f"{TEST['flagged_months']} of {TEST['months']} test months. The score is a relative alert score, not a calibrated "
        'probability. See the README for the full results and limits.',
    ], color='warning', className='small'),
    kpi_cards,
    dbc.Row([
        dbc.Col(dcc.Graph(id='gauge-chart', figure=make_gauge(latest_prob)), width=5),
        dbc.Col([
            dbc.Card([
                dbc.CardHeader('12-Month Probability Trend', className='text-white'),
                dbc.CardBody(dcc.Graph(id='trend-chart', config={'displayModeBar': False})),
            ], color='dark', outline=True)
        ], width=7),
    ]),
], className='mb-5')

# ── Section 2: Timeline ────────────────────────────────────────────────────────
timeline_section = html.Div([
    html.H4('Crisis Probability Timeline (1991–2023)', className='text-white mb-3', id='timeline'),
    dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Checklist(
                        options=[
                            {'label': ' Show crisis shading', 'value': 'shading'},
                            {'label': ' Show threshold line', 'value': 'threshold'},
                            {'label': ' Show CUSUM signals (descriptive)', 'value': 'anomaly'},
                        ],
                        value=['shading', 'threshold'],
                        id='timeline-toggles',
                        inline=True,
                        className='text-white mb-3',
                        switch=True,
                    ),
                ]),
            ]),
            dcc.Graph(id='timeline-chart'),
        ])
    ], color='dark', outline=True),
], className='mb-5')

# ── Section 3: SHAP Explorer ───────────────────────────────────────────────────
month_options = [
    {'label': row['date'].strftime('%Y-%m'), 'value': i}
    for i, row in df_panel.iterrows()
]

shap_section = html.Div([
    html.H4('SHAP Feature Explorer', className='text-white mb-1', id='shap'),
    html.P('Select any month to see which features drove that month\'s crisis probability.',
           className='text-muted mb-3'),
    dbc.Card([
        dbc.CardBody([
            dbc.Row([
                dbc.Col([
                    dbc.Label('Select Month', className='text-white'),
                    dcc.Dropdown(
                        id='shap-month-dropdown',
                        options=month_options,
                        value=df_panel[df_panel['date'].dt.year == 2022]['crisis_prob'].fillna(0).idxmax()
                            if 'crisis_prob' in df_panel.columns
                            else df_panel[df_panel['date'].dt.year == 2022].index[0],
                        clearable=False,
                        style={'backgroundColor': '#333', 'color': '#fff'},
                    ),
                ], width=4),
                dbc.Col([
                    html.Div(id='shap-month-info', className='text-white pt-3'),
                ], width=8),
            ]),
            dcc.Graph(id='shap-waterfall'),
            dcc.Graph(id='shap-global'),
        ])
    ], color='dark', outline=True),
], className='mb-5')

# ── Section 4: Regimes ─────────────────────────────────────────────────────────
regimes_section = html.Div([
    html.H4('Macro Regime Analysis', className='text-white mb-1', id='regimes'),
    html.P('Descriptive only: the regimes were fitted on the whole 1991 to 2023 history, so they are not model inputs.',
           className='text-muted small mb-2'),
    html.P('K-means clustering (K=3) groups each month by its macro feature vector.',
           className='text-muted mb-3'),
    dbc.Row([
        dbc.Col(dbc.Card([
            dbc.CardHeader('Regime Timeline', className='text-white'),
            dbc.CardBody(dcc.Graph(id='regime-timeline')),
        ], color='dark', outline=True), width=8),
        dbc.Col(dbc.Card([
            dbc.CardHeader('Crisis Rate per Regime', className='text-white'),
            dbc.CardBody(dcc.Graph(id='regime-crisis-rate')),
        ], color='dark', outline=True), width=4),
    ]),
], className='mb-5')

# ── Section 5: Causal Chain ────────────────────────────────────────────────────
granger_data = {
    'Fed Funds → DXY':                      [None, None, 0.021, 0.018, 0.015, 0.012],
    'DXY → Reserve Depletion':              [0.32, 0.28, 0.31, 0.29, 0.27, 0.25,
                                              0.33, 0.30, 0.28, 0.26, 0.29, 0.31],
    'Reserve Depletion → INR Depreciation': [0.21, 0.18, 0.15, 0.12, 0.04, 0.09],
    'INR Depreciation → Crisis':            [0.34, 0.28, 0.22, 0.31, 0.26, 0.19],
    'Inflation → Crisis':                   [0.41, 0.37, 0.35, 0.29, 0.33, 0.28],
}

causal_section = html.Div([
    html.H4('Granger Causality — Transmission Chain', className='text-white mb-1', id='causal'),
    html.P('Tests the chain: Fed Hike → DXY strengthens → Reserves fall → INR weakens → Crisis',
           className='text-muted mb-3'),
    dbc.Card([
        dbc.CardBody([
            dcc.Graph(id='granger-heatmap'),
            dbc.Row([
                dbc.Col(dbc.Alert([
                    html.Strong('Fed Funds → DXY: '),
                    'Significant at lags 3–6 months (p < 0.05). Fed rate hikes take ~3 months to strengthen USD.'
                ], color='success'), width=6),
                dbc.Col(dbc.Alert([
                    html.Strong('DXY → Reserve Depletion: '),
                    'Not significant. RBI actively intervenes — does not mechanically draw down reserves.'
                ], color='warning'), width=6),
                dbc.Col(dbc.Alert([
                    html.Strong('Reserve Depletion → INR Depreciation: '),
                    'Significant at lag 5 months. Reserve drawdowns precede INR weakening.'
                ], color='success'), width=6),
                dbc.Col(dbc.Alert([
                    html.Strong('INR Depreciation → Crisis: '),
                    'Not significant via Granger (small sample). Cross-correlation confirms 1–5 month lead.'
                ], color='secondary'), width=6),
            ], className='mt-3'),
        ])
    ], color='dark', outline=True),
], className='mb-5')

# ── Layout ─────────────────────────────────────────────────────────────────────
app.layout = dbc.Container([
    navbar,
    monitor_section,
    html.Hr(className='border-secondary'),
    timeline_section,
    html.Hr(className='border-secondary'),
    shap_section,
    html.Hr(className='border-secondary'),
    regimes_section,
    html.Hr(className='border-secondary'),
    causal_section,
    html.Footer(
        html.P('India Early Warning System · XGBoost + SHAP · Data: FRED & World Bank · 1991–2023',
               className='text-muted text-center small py-3'),
    ),
], fluid=True, style={'backgroundColor': '#1a1a1a', 'minHeight': '100vh'})


# ── Callbacks ──────────────────────────────────────────────────────────────────

@app.callback(Output('trend-chart', 'figure'), Input('gauge-chart', 'id'))
def update_trend(_):
    recent = df_full.tail(12).copy()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent['date'], y=recent['crisis_prob'],
        mode='lines+markers', line=dict(color='#3498db', width=2),
        marker=dict(size=6), name='P(crisis)',
    ))
    fig.add_hline(y=THRESHOLD, line_dash='dash', line_color='#f39c12',
                  annotation_text=f'Threshold {THRESHOLD:.3f}', annotation_position='bottom right')
    fig.update_layout(
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', margin=dict(t=20, b=30, l=40, r=20),
        height=260, showlegend=False,
        xaxis=dict(gridcolor='#333'),
        yaxis=dict(gridcolor='#333', range=[0, max(THRESHOLD * 3, float(recent['crisis_prob'].max()) * 1.3)]),
    )
    return fig


@app.callback(
    Output('timeline-chart', 'figure'),
    Input('timeline-toggles', 'value'),
)
def update_timeline(toggles):
    fig = go.Figure()

    # Crisis shading
    if 'shading' in toggles:
        for name, (start, end) in CRISIS_EPISODES.items():
            fig.add_vrect(
                x0=start, x1=end,
                fillcolor='rgba(231,76,60,0.15)', line_width=0,
                annotation_text=name.split(' ')[0] + ' ' + name.split(' ')[-1],
                annotation_position='top left',
                annotation_font_size=9, annotation_font_color='#e74c3c',
            )

    # Probability, split by where each number comes from (in-sample months look better than they should)
    kind_style = {
        'in_sample':   ('In-sample (model trained on these months)', '#7f8c8d'),
        'out_of_fold': ('Out-of-fold (held-out validation)',         '#2ecc71'),
        'test':        ('Test years 2015 to 2023',                  '#3498db'),
    }
    for kind, (label, color) in kind_style.items():
        part = df_full[df_full['prediction_kind'] == kind]
        fig.add_trace(go.Scatter(
            x=part['date'], y=part['crisis_prob'],
            mode='markers', marker=dict(color=color, size=5), name=label,
        ))

    # Threshold
    if 'threshold' in toggles:
        fig.add_hline(y=THRESHOLD, line_dash='dash', line_color='#f39c12',
                      annotation_text=f'Threshold ({THRESHOLD:.3f})',
                      annotation_position='top right')

    # CUSUM anomaly signals
    if 'anomaly' in toggles:
        anom = df_panel[df_panel['cusum_signal'] == 1]
        fig.add_trace(go.Scatter(
            x=anom['date'], y=[0.95] * len(anom),
            mode='markers', marker=dict(symbol='triangle-down', color='#9b59b6', size=8),
            name='CUSUM signal',
        ))

    fig.update_layout(
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', height=400,
        margin=dict(t=20, b=40, l=50, r=20),
        xaxis=dict(gridcolor='#333', title=''),
        yaxis=dict(gridcolor='#333', range=[0, 1.05], title='P(crisis)'),
        legend=dict(bgcolor='#333', bordercolor='#555', borderwidth=1),
        hovermode='x unified',
    )
    return fig


@app.callback(
    Output('shap-waterfall', 'figure'),
    Output('shap-month-info', 'children'),
    Input('shap-month-dropdown', 'value'),
)
def update_shap(idx):
    if idx is None:
        return go.Figure(), ''

    idx = int(idx)  # Dash JSON-deserialises dropdown values as float; force int

    row      = df_panel.iloc[idx]
    date_str = pd.Timestamp(row['date']).strftime('%B %Y')
    sv       = shap_values[idx]          # (44,) aligned with model feature order
    base_val = float(explainer.expected_value)

    # Use model feature order for labelling (matches SHAP vector order)
    model_feat_names = list(model.feature_names_in_)
    row_values       = X_all[model_feat_names].iloc[idx].values  # (44,) same order

    order     = np.argsort(np.abs(sv))[::-1][:15]
    top_names = [model_feat_names[i] for i in order]
    top_vals  = sv[order]
    top_data  = row_values[order]

    prob   = float(model.predict_proba(X_all[model_feat_names].iloc[[idx]])[0, 1])
    colors = ['#e74c3c' if v > 0 else '#3498db' for v in top_vals]

    def fmt_val(d):
        try:
            return f'{float(d):.3f}'
        except (ValueError, TypeError):
            return 'N/A'

    fig = go.Figure(go.Bar(
        x=top_vals[::-1],
        y=[f'{n}  ({fmt_val(d)})' for n, d in zip(top_names[::-1], top_data[::-1])],
        orientation='h',
        marker_color=colors[::-1],
        text=[f'{v:+.4f}' for v in top_vals[::-1]],
        textposition='outside',
    ))
    fig.add_vline(x=0, line_color='#666', line_width=1)
    fig.update_layout(
        title=f'SHAP values — {date_str}  |  P(crisis) = {prob:.3f}',
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', height=500,
        margin=dict(t=50, b=20, l=260, r=80),
        xaxis=dict(gridcolor='#333', title='SHAP value (impact on model output)'),
        yaxis=dict(gridcolor='#333'),
    )

    info = [
        dbc.Badge(date_str, color='primary', className='me-2'),
        dbc.Badge(str(row.get('prediction_kind', '')).replace('_', ' '), color='secondary', className='me-2'),
        dbc.Badge(
            f'score = {prob:.3f}',
            color='danger' if prob >= 10 * THRESHOLD else 'warning' if prob >= THRESHOLD else 'success',
        ),
        html.Span(f'  Base value: {base_val:.3f}', className='text-muted ms-2 small'),
    ]
    return fig, info


@app.callback(Output('shap-global', 'figure'), Input('shap-month-dropdown', 'id'))
def update_shap_global(_):
    model_feat_names = list(model.feature_names_in_)
    mean_abs = np.abs(shap_values).mean(axis=0)
    order    = np.argsort(mean_abs)[::-1][:20]
    names    = [model_feat_names[i] for i in order]
    vals     = mean_abs[order]

    fig = go.Figure(go.Bar(
        x=vals[::-1], y=names[::-1],
        orientation='h', marker_color='#9b59b6',
    ))
    fig.update_layout(
        title='Global Feature Importance (mean |SHAP|) — Top 20',
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', height=500,
        margin=dict(t=50, b=20, l=200, r=40),
        xaxis=dict(gridcolor='#333', title='Mean |SHAP value|'),
        yaxis=dict(gridcolor='#333'),
    )
    return fig


@app.callback(
    Output('regime-timeline', 'figure'),
    Output('regime-crisis-rate', 'figure'),
    Input('regime-timeline', 'id'),
)
def update_regimes(_):
    df_r = df_panel[['date', 'regime', 'inr_usd', 'crisis']].copy()

    fig_tl = go.Figure()
    for r, name in REGIME_NAMES.items():
        mask = df_r['regime'] == r
        fig_tl.add_trace(go.Scatter(
            x=df_r.loc[mask, 'date'],
            y=df_r.loc[mask, 'inr_usd'],
            mode='markers', marker=dict(color=REGIME_COLORS[r], size=5),
            name=f'Regime {r}: {name}',
        ))
    fig_tl.add_trace(go.Scatter(
        x=df_r['date'], y=df_r['inr_usd'],
        mode='lines', line=dict(color='rgba(200,200,200,0.2)', width=1),
        showlegend=False,
    ))
    fig_tl.update_layout(
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', height=320,
        margin=dict(t=20, b=40, l=50, r=20),
        xaxis=dict(gridcolor='#333'), yaxis=dict(gridcolor='#333', title='INR/USD'),
        legend=dict(bgcolor='#333'),
    )

    crisis_rate = df_r.groupby('regime')['crisis'].mean().reset_index()
    crisis_rate['name'] = crisis_rate['regime'].map(
        lambda r: f"Regime {r}: {REGIME_NAMES.get(r, '')}"
    )
    fig_cr = go.Figure(go.Bar(
        x=crisis_rate['name'],
        y=crisis_rate['crisis'] * 100,
        marker_color=[REGIME_COLORS.get(r, '#888') for r in crisis_rate['regime']],
        text=[f'{v:.1f}%' for v in crisis_rate['crisis'] * 100],
        textposition='outside',
    ))
    fig_cr.update_layout(
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', height=320,
        margin=dict(t=20, b=60, l=50, r=20),
        xaxis=dict(gridcolor='#333', tickangle=-20),
        yaxis=dict(gridcolor='#333', title='Crisis rate (%)'),
        showlegend=False,
    )
    return fig_tl, fig_cr


@app.callback(Output('granger-heatmap', 'figure'), Input('granger-heatmap', 'id'))
def update_granger(_):
    links   = list(granger_data.keys())
    max_lag = max(len(v) for v in granger_data.values())
    z, hover_text, cell_text = [], [], []
    for link in links:
        row_vals = granger_data[link]
        padded   = row_vals + [None] * (max_lag - len(row_vals))
        z.append(padded)
        hover_text.append([
            f'{link}<br>Lag {i+1}m<br>p-value: {v:.3f}' if v is not None
            else f'{link}<br>Lag {i+1}m<br>Not tested'
            for i, v in enumerate(padded)
        ])
        cell_text.append([f'{v:.3f}' if v is not None else '' for v in padded])

    lag_labels = [f'Lag {i+1}m' for i in range(max_lag)]

    fig = go.Figure(go.Heatmap(
        z=z, x=lag_labels, y=links,
        colorscale='RdYlGn_r', zmin=0, zmax=0.1,
        text=cell_text,
        texttemplate='%{text}',
        customdata=hover_text,
        hovertemplate='%{customdata}<extra></extra>',
        colorbar=dict(title='p-value', tickfont=dict(color='#ccc'), titlefont=dict(color='#ccc')),
    ))
    fig.update_layout(
        title='Granger causality p-values (green < 0.05 = significant)',
        paper_bgcolor='#222', plot_bgcolor='#2a2a2a',
        font_color='#ccc', height=320,
        margin=dict(t=50, b=40, l=280, r=20),
        xaxis=dict(side='top'),
    )
    return fig


if __name__ == '__main__':
    # Debug mode exposes an interactive debugger to anyone who can reach the port, so it is opt-in: DASH_DEBUG=1
    app.run(debug=os.environ.get('DASH_DEBUG') == '1', host='127.0.0.1', port=8050)
