# spacex_dash_app.py
from pathlib import Path
import socket
import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html, Input, Output
from model_comparison import train_and_compare, prepare_data

DATA = Path(__file__).with_name("spacex_launch_geo.csv")
spacex_df = pd.read_csv(DATA)
spacex_df, model_X, model_y = prepare_data(spacex_df)
model_scores, selected_model, selected_cm, n_launches, n_successes, temporal_metrics = train_and_compare(spacex_df)
outer_folds = min(5, int(model_y.value_counts().min()))
cv_repeats = 5
baseline_f1 = float(model_scores.loc[model_scores['Model'].eq('Majority baseline'), 'F1'].iloc[0])
selected_f1 = float(model_scores.loc[model_scores['Model'].eq(selected_model), 'F1'].iloc[0])

# --- helper: find likely column name among candidates ---
def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

LAUNCH_COL   = find_col(spacex_df, ['Launch Site','Launch_Site','LaunchSite'])
CLASS_COL    = find_col(spacex_df, ['class','Class','outcome','Outcome','landing_class'])
PAYLOAD_COL  = find_col(spacex_df, ['Payload Mass (kg)','PayloadMass','Payload Mass','Payload'])
BOOSTER_COL  = 'Booster Category' if 'Booster Category' in spacex_df else None

# If any essential column missing, raise readable error
if LAUNCH_COL is None or CLASS_COL is None or PAYLOAD_COL is None:
    raise SystemExit(f"Missing expected column. Available columns: {spacex_df.columns.tolist()}")

# Normalize class to numeric 0/1 (coerce non-numeric to NaN)
spacex_df[CLASS_COL] = model_y.reindex(spacex_df.index)
spacex_df = spacex_df.dropna(subset=[CLASS_COL]).copy()
spacex_df[CLASS_COL] = spacex_df[CLASS_COL].astype(int)

# compute slider bounds
min_payload = int(spacex_df[PAYLOAD_COL].min())
max_payload = int(pd.to_numeric(spacex_df[PAYLOAD_COL], errors="coerce").max())

# --- build Dash app ---
app = Dash(__name__)
app.layout = html.Div([
    html.H1("SpaceX Launch Records Dashboard", style={'textAlign':'center'}),
    html.H2("First-stage landing model performance", style={'textAlign':'center'}),
    html.P(f"Exploratory only: {selected_model} mean CV F1 {selected_f1:.3f}; always-success baseline {baseline_f1:.3f}; gap {selected_f1 - baseline_f1:.3f}. Attempted landings only: {n_launches} rows, {n_successes} successes. No demonstrated predictive skill on this small dataset.",
           style={'textAlign':'center', 'fontWeight':'bold'}),
    html.P(f"Selection rule: highest mean F1 across repeated nested stratified cross-validation ({outer_folds} outer folds × {cv_repeats} repeats; "
           "up to 3-fold inner CV tunes each model; recall breaks ties). Metrics below are outer-fold means ± standard deviation. "
           "F1 is primary because it balances precision and recall for successful landings; accuracy, balanced accuracy, precision, "
           "and recall are also shown. This evaluates Logistic Regression, SVM, Decision Tree, KNN, Random Forest, and Extra Trees. "
           "Features: payload mass, launch site, derived booster category, and orbit. Outcome text, flight number, coordinates, and exact date are excluded.",
           style={'maxWidth':'1050px','margin':'0 auto 18px','color':'#444'}),
    html.P('The apparent F1 advantage is small and within fold-to-fold variation; treat the models as statistically indistinguishable. The chronological test has only six samples. This is an exploratory analysis, not a validated landing predictor.', style={'maxWidth':'1050px','margin':'0 auto 12px','color':'#555'}),
    dcc.Graph(id='model-comparison-chart'),
    html.Div(id='model-metrics-table', style={'maxWidth':'1050px','margin':'auto'}),
    dcc.Graph(id='best-model-confusion-matrix'),
    html.P(f'Time-ordered 80/20 evaluation: {temporal_metrics if temporal_metrics else "not available"}', style={'textAlign':'center'}),

    html.Div([
        dcc.Dropdown(
            id='site-dropdown',
            options=[{'label':'All Sites','value':'ALL'}] + [
                {'label': s, 'value': s} for s in sorted(spacex_df[LAUNCH_COL].unique())
            ],
            value='ALL',
            placeholder='Select a Launch Site here',
            searchable=True,
            style={'width':'70%'}
        )
    ], style={'display':'flex','justifyContent':'center','marginTop':20}),

    html.Div([
        dcc.Graph(id='success-pie-chart', style={'width':'48%','display':'inline-block'}),
        dcc.Graph(id='success-payload-scatter-chart', style={'width':'48%','display':'inline-block'})
    ], style={'display':'flex','justifyContent':'space-around','alignItems':'flex-start','marginTop':20}),

    html.Div([
        html.Label("Payload range (kg)"),
        dcc.RangeSlider(
            id='payload-slider',
            min=0,
            max=max_payload,
            step=max(1, max_payload // 10),
            marks={i: str(i) for i in range(0, max_payload + 1, max(1, max_payload // 5))},
            value=[min_payload, max_payload]
        )
    ], style={'width':'80%','margin':'40px auto'})
])

metrics = model_scores.melt(id_vars='Model', value_vars=['F1','Balanced accuracy'], var_name='Metric', value_name='Score')
model_comparison_figure = px.bar(metrics, x='Model', y='Score', color='Metric', barmode='group', title='Repeated nested cross-validation (mean scores)', range_y=[0,1])
model_comparison_figure.update_layout(legend_title_text='Metric')
confusion_figure = px.imshow(selected_cm, text_auto=True, x=['Predicted failure','Predicted success'], y=['Actual failure','Actual success'], color_continuous_scale='Blues', title=f'{selected_model}: pooled outer-fold confusion matrix')

@app.callback(Output('model-comparison-chart','figure'), Input('site-dropdown','value'))
def show_model_comparison(_):
    return model_comparison_figure

@app.callback(Output('model-metrics-table','children'), Input('site-dropdown','value'))
def show_model_metrics(_):
    cols = ['Model','Accuracy','Balanced accuracy','Precision','Recall','F1']
    head = html.Tr([html.Th(c + ' (mean ± SD)' if c != 'Model' else c) for c in cols])
    body = [html.Tr([html.Td(row[c] if c == 'Model' else f"{row[c]:.3f} ± {0 if pd.isna(row.get(c + ' SD', 0)) else row.get(c + ' SD', 0):.3f}") for c in cols],
                    style={'fontWeight':'bold' if row['Model'] == selected_model else 'normal'})
            for _, row in model_scores.iterrows()]
    return html.Table([html.Thead(head), html.Tbody(body)],
                      style={'width':'100%','borderCollapse':'collapse','textAlign':'center'})

@app.callback(Output('best-model-confusion-matrix','figure'), Input('site-dropdown','value'))
def show_confusion(_):
    return confusion_figure

# --- Callback for pie chart (Task 2) ---
@app.callback(
    Output('success-pie-chart','figure'),
    Input('site-dropdown','value')
)
def update_pie(selected_site):
    if selected_site == 'ALL':
        # sum of successes per site
        df_all = spacex_df.groupby(LAUNCH_COL, as_index=False).agg(success_rate=(CLASS_COL, 'mean'), launches=(CLASS_COL, 'size'))
        fig = px.bar(df_all, x=LAUNCH_COL, y='success_rate', hover_data=['launches'],
                     title='Attempted landing success rate by site (launch count on hover)', range_y=[0, 1])
        return fig
    else:
        df_site = spacex_df[spacex_df[LAUNCH_COL] == selected_site]
        success = int((df_site[CLASS_COL] == 1).sum())
        failure = int((df_site[CLASS_COL] == 0).sum())
        fig = px.bar(x=['Failure','Success'], y=[failure, success],
                     title=f'Attempted landing outcomes for site: {selected_site}', labels={'x':'Outcome','y':'Launches'})
        return fig

# --- Callback for payload vs success scatter (Task 4) ---
@app.callback(
    Output('success-payload-scatter-chart','figure'),
    Input('site-dropdown','value'),
    Input('payload-slider','value')
)
def update_scatter(selected_site, payload_range):
    low, high = payload_range
    # filter by payload
    dff = spacex_df[(spacex_df[PAYLOAD_COL] >= low) & (spacex_df[PAYLOAD_COL] <= high)]

    if selected_site != 'ALL':
        dff = dff[dff[LAUNCH_COL] == selected_site]

    color_col = BOOSTER_COL if BOOSTER_COL is not None else LAUNCH_COL

    fig = px.strip(
        dff,
        x=PAYLOAD_COL,
        y=CLASS_COL,
        color=color_col,
        hover_data=[LAUNCH_COL, PAYLOAD_COL],
        title=('Payload vs Outcome' + (f' for {selected_site}' if selected_site!='ALL' else ' for All Sites')),
        labels={PAYLOAD_COL:'Payload Mass (kg)', CLASS_COL:'Class'}
    )
    fig.update_yaxes(tickvals=[0,1], ticktext=['Failure','Success'])
    return fig

# --- run app (Dash v3+) ---
if __name__ == '__main__':
    port = 8050
    while port < 8100:
        with socket.socket() as probe:
            try:
                probe.bind(('127.0.0.1', port))
                break
            except OSError:
                port += 1
    if port == 8100:
        raise OSError('No available dashboard port between 8050 and 8099')
    print(f'Dashboard available at http://127.0.0.1:{port}/')
    app.run(debug=False, host='127.0.0.1', port=port)
