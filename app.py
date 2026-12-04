
"""Unicorn Forecasters — real US20 feature data + saved US23 random forest + SHAP + optional Neo4j."""
from pathlib import Path
import math
import uuid
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from services import INPUT_TRAITS, load_model, load_companies, score_company, graph_query, save_new_startup

st.set_page_config(page_title='Unicorn Forecasters | Integrated MVP', page_icon='🚀', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
.stApp{background:#f4f7fc;color:#142441}
[data-testid="stSidebar"]{background:linear-gradient(165deg,#0e1b31,#172f51)}
[data-testid="stSidebar"] *{color:#eaf2ff!important}
section[data-testid="stMain"] [data-testid="stRadio"] div[role="radiogroup"] label p{color:#000!important;-webkit-text-fill-color:#000!important;font-weight:800!important;font-size:17px!important}
.block-container{max-width:1440px;padding-top:1.3rem}
h1,h2,h3{color:#142441!important}
[data-testid="stMetric"]{background:white;padding:14px;border:1px solid #e2e9f3;border-radius:12px}
[data-testid="stVerticalBlockBorderWrapper"]{background:white;border-radius:13px}
</style>''', unsafe_allow_html=True)

st.markdown("""
<style>
/* Main page background */
.stApp {
    background-color: #F4F6FC;
    color: #172B4D;
}

/* Headings and normal text */
h1, h2, h3, h4, h5, h6, p {
    color: #172B4D !important;
}

/* All input labels: black */
label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label,
[data-testid="stRadio"] p {
    color: #111111 !important;
    opacity: 1 !important;
}

/* Existing Company / New Startup options */
[data-testid="stRadio"] label span,
[data-testid="stRadio"] label div {
    color: #111111 !important;
}

/* Text input boxes */
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
    border: 1px solid #B0B8C5 !important;
    border-radius: 8px !important;
}

/* Placeholder text */
input::placeholder {
    color: #667085 !important;
    opacity: 1 !important;
}

/* Dropdowns */
[data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #111111 !important;
    border: 1px solid #B0B8C5 !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] input {
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}

/* Dropdown menu options */
[role="listbox"],
[role="option"] {
    background-color: #FFFFFF !important;
    color: #111111 !important;
}

/* Help text */
[data-testid="stCaptionContainer"] {
    color: #526179 !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>
/* Unified accessible alerts: outer AND nested BaseWeb notification */
section[data-testid="stMain"] div[data-testid="stAlert"],
section[data-testid="stMain"] div[data-testid="stAlert"] > div,
section[data-testid="stMain"] div[data-testid="stAlert"] [data-baseweb="notification"],
section[data-testid="stMain"] [data-baseweb="notification"],
section[data-testid="stMain"] [data-baseweb="notification"] > div {
    background: #FFFFFF !important;
    background-color: #FFFFFF !important;
    background-image: none !important;
    color: #111111 !important;
    border-color: #D1D5DB !important;
    box-shadow: none !important;
}
section[data-testid="stMain"] div[data-testid="stAlert"] {
    border: 1px solid #D1D5DB !important;
    border-radius: 10px !important;
    overflow: hidden !important;
}
section[data-testid="stMain"] div[data-testid="stAlert"] *,
section[data-testid="stMain"] [data-baseweb="notification"] *,
section[data-testid="stMain"] div[data-testid="stAlert"] p,
section[data-testid="stMain"] div[data-testid="stAlert"] strong {
    color: #111111 !important;
    -webkit-text-fill-color: #111111 !important;
}
section[data-testid="stMain"] div[data-testid="stAlert"] svg,
section[data-testid="stMain"] [data-baseweb="notification"] svg {
    color: #111111 !important;
    stroke: #111111 !important;
}
section[data-testid="stMain"] div[data-testid="stAlert"] a {
    color: #111111 !important;
    text-decoration: underline !important;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""<style>
section[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
section[data-testid="stMain"] label p {color:#111111!important;-webkit-text-fill-color:#111111!important;font-weight:750!important;opacity:1!important}
section[data-testid="stSidebar"] label p {color:#eaf2ff!important;-webkit-text-fill-color:#eaf2ff!important}
[data-testid="stMetricValue"] *,[data-testid="stMetricLabel"] * {color:#142441!important;-webkit-text-fill-color:#142441!important}
</style>""",unsafe_allow_html=True)

# Light financial background (visual only; does not affect model, SHAP or Neo4j).
import base64
_background_file = Path(__file__).resolve().parent / 'assets' / 'light_finance_background.jpg'
if _background_file.exists():
    _background_b64 = base64.b64encode(_background_file.read_bytes()).decode('ascii')
    st.markdown(f"""<style>
    .stApp {{
      background: linear-gradient(rgba(248,251,255,.30),rgba(248,251,255,.30)),
                  url('data:image/jpeg;base64,{_background_b64}') center center / cover fixed !important;
    }}
    section[data-testid="stMain"] {{background:transparent !important;}}
    section[data-testid="stMain"] .block-container {{
      background:rgba(255,255,255,.52);
      border-radius:20px;
      padding-left:2rem; padding-right:2rem;
    }}
    section[data-testid="stMain"] [data-testid="stMetric"],
    section[data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] {{
      background:rgba(255,255,255,.92) !important;
      border:1px solid rgba(170,199,232,.6) !important;
      border-radius:14px;
    }}
    section[data-testid="stMain"] [data-testid="stWidgetLabel"] *,
    section[data-testid="stMain"] label p {{
      color:#101c34 !important;-webkit-text-fill-color:#101c34 !important;
      font-weight:750 !important;
    }}
    section[data-testid="stSidebar"] {{
      background:linear-gradient(165deg,#0e1b31,#172f51) !important;
    }}
    </style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner='Loading saved Random Forest model…')
def model(): return load_model()

@st.cache_data(show_spinner='Loading real US20 company records…')
def data(): return load_companies()

try:
    bundle = model()
    companies = data()
except Exception as e:
    st.error(f'Unable to start real-data dashboard: {e}')
    st.info('Check model/us23_random_forest_v2.joblib, model/us17_preprocess.py and data/US20_train.csv.')
    st.stop()


def display(v, kind=None):
    if v is None or (isinstance(v, str) and not v.strip()): return 'Unavailable'
    try:
        if pd.isna(v): return 'Unavailable'
    except (TypeError, ValueError): pass
    if kind == 'dollars': return f'${float(v):,.0f}'
    if kind == 'integer': return f'{int(float(v)):,}'
    return str(v)


def num(v):
    try: return float(v) if pd.notna(v) else None
    except (TypeError, ValueError): return None


def original_dollars(v):
    n = num(v)
    return None if n is None or not math.isfinite(n) or n > 700 else max(0.0, math.expm1(n))


def neo4j_config():
    """Find Neo4j credentials no matter where Streamlit was launched from.
    Order: st.secrets -> .streamlit/secrets.toml next to app.py -> NEO4J_* env vars."""
    keys = ('uri', 'username', 'password', 'database')
    def clean(d):
        return {k: str(d.get(k, '') or '').strip().strip('"\'') for k in keys}
    try:
        conf = st.secrets.get('neo4j', {})
        cfg = clean(conf)
        if all(cfg.get(k) for k in ('uri', 'username', 'password')):
            return cfg
    except Exception:
        pass
    try:
        import tomllib
        f = Path(__file__).resolve().parent / '.streamlit' / 'secrets.toml'
        if f.exists():
            with open(f, 'rb') as fh:
                cfg = clean(tomllib.load(fh).get('neo4j', {}))
            if all(cfg.get(k) for k in ('uri', 'username', 'password')):
                return cfg
    except Exception:
        pass
    import os
    return clean({'uri': os.getenv('NEO4J_URI'), 'username': os.getenv('NEO4J_USERNAME'),
                  'password': os.getenv('NEO4J_PASSWORD'), 'database': os.getenv('NEO4J_DATABASE')})


def graph_panel(company_id):
    st.subheader('🕸️ Neo4j Knowledge Graph')
    is_new = str(company_id).startswith('new:')
    is_saved = company_id in st.session_state.get('saved_new_ids', set())

    if is_new and not is_saved:
        # Local preview based exclusively on the user's submitted inputs.
        # This is NOT a Neo4j read or a persisted database relationship.
        record = st.session_state.get('last_record', {})
        if str(record.get('id')) != str(company_id):
            st.info('Score a new startup first to preview its graph.')
            return
        name = str(record.get('company_name') or company_id)
        preview_edges = []
        sector = record.get('sector')
        if sector is not None and pd.notna(sector) and str(sector).strip():
            preview_edges.append((name, str(sector), 'Sector (user supplied)'))
        if record.get('location_known') == 1:
            for key, yes, no, label in [
                ('is_usa', 'USA', 'Outside USA', 'Geography class'),
                ('is_hub', 'Startup hub', 'Non-hub', 'Hub class'),
            ]:
                val = record.get(key)
                if val is not None and pd.notna(val):
                    preview_edges.append((name, yes if int(val) == 1 else no, label))
        st.info('Preview only — generated from your submitted fields. Not saved to Neo4j. Use “Save Startup to Neo4j” above to persist these relationships.')
        if not preview_edges:
            st.warning('No sector or known geographic attributes available to show as graph relationships.')
            return
        draw_company_graph(name, preview_edges)
        st.dataframe(pd.DataFrame([{'Company': a, 'Relationship': relation, 'Attribute': b} for a, b, relation in preview_edges]), hide_index=True, use_container_width=True)
        return

    config = neo4j_config()
    if not all(config.get(k) for k in ('uri','username','password')):
        st.warning('Neo4j not configured. Add credentials to .streamlit/secrets.toml. No graph data is fabricated.')
        return
    try:
        edges, message = graph_query(company_id, config)
    except Exception as e:
        st.error(f'Neo4j connection/query failed: {type(e).__name__}: {e}')
        st.caption('Aura troubleshooting: confirm instance is running, check URI/database in .streamlit/secrets.toml, and test port 7687. Secure direct bolt+s is tried if neo4j+s routing fails.')
        st.caption('Confirm Aura instance is running, TLS works, database name, :Company label and company ID property.')
        return
    if message:
        st.info(message)
    if not edges:
        return
    company_name = str(edges[0].get('company') or company_id)
    graph_edges = [(company_name, str(r['neighbor']), str(r['relationship'])) for r in edges]
    st.caption('Live Neo4j relationships returned from Aura.')
    draw_company_graph(company_name, graph_edges)
    st.dataframe(pd.DataFrame(edges)[['company', 'relationship', 'neighbor', 'neighbor_labels']], hide_index=True, use_container_width=True)


def draw_company_graph(company_name, graph_edges):
    import networkx as nx
    G = nx.Graph()
    G.add_node(company_name)
    for source, target, relation in graph_edges:
        G.add_edge(source, target, relationship=relation)
    pos = nx.spring_layout(G, seed=42)
    ex, ey = [], []
    for a, b in G.edges:
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ex, y=ey, mode='lines', line=dict(width=2, color='#627b9c'), hoverinfo='skip'))
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in G], y=[pos[n][1] for n in G],
        mode='markers+text', text=list(G), textposition='top center',
        marker=dict(size=[26 if n == company_name else 18 for n in G],
                    color=['#1d4ed8' if n == company_name else '#0f766e' for n in G]),
        textfont=dict(color='#000000', family='Arial Black, Arial, sans-serif', size=12),
        hovertemplate='%{text}<extra></extra>',
    ))
    fig.update_layout(height=370, showlegend=False, paper_bgcolor='white', plot_bgcolor='white',
                      xaxis=dict(visible=False), yaxis=dict(visible=False),
                      margin=dict(l=35, r=35, t=45, b=35))
    st.plotly_chart(fig, use_container_width=True)


def explanation_chart(scored):
    frame = readable_features(scored['features'].nlargest(14,'abs_shap').sort_values('shap_value'))
    fig = px.bar(frame,x='shap_value',y='feature',orientation='h',color='shap_value',
                 color_continuous_scale='RdBu_r',color_continuous_midpoint=0,
                 labels={'shap_value':'SHAP contribution (probability units)','feature':'Model feature'})
    # SHAP chart: readable black, bold axis labels on the light dashboard.
    fig.update_layout(
        height=460,
        coloraxis_showscale=False,
        paper_bgcolor='white',
        plot_bgcolor='white',
        font=dict(family='Arial, sans-serif', color='#000000', size=15),
        margin=dict(l=20, r=25, t=20, b=45),
        xaxis=dict(
            title_font=dict(family='Arial Black, Arial, sans-serif', size=17, color='#000000'),
            tickfont=dict(family='Arial, sans-serif', size=14, color='#000000'),
            linecolor='#000000',
            zerolinecolor='#666666',
        ),
        yaxis=dict(
            title_font=dict(family='Arial Black, Arial, sans-serif', size=17, color='#000000'),
            tickfont=dict(family='Arial Black, Arial, sans-serif', size=15, color='#000000'),
            automargin=True,
        ),
    )
    st.plotly_chart(fig,use_container_width=True)
    st.caption('Actual TreeExplainer values from tuned Random Forest v2. SHAP explains model behavior, not causal effects.')


def overview(record, scored, existing):
    st.markdown('## Analysis Overview')
    a,b,c = st.columns(3)
    with a:
        with st.container(border=True):
            st.subheader('🏢 Company Overview')
            st.markdown(f'**{display(record.get("company_name",record.get("id")))}**')
            st.write('Company ID:', display(record.get('id')))
            st.write('Sector:', display(record.get('sector')))
            st.write('Scoring cutoff:', display(record.get('as_of')))
            st.write('Located in the USA:', 'True' if record.get('is_usa') == 1 else 'False' if record.get('is_usa') == 0 else 'Unavailable')
            st.write('Located in a Startup Hub:', 'True' if record.get('is_hub') == 1 else 'False' if record.get('is_hub') == 0 else 'Unavailable')
    with b:
        with st.container(border=True):
            st.subheader('📈 Predicted Success Probability')
            st.metric('Provisional 2-year exit prediction',f'{scored["probability"]:.2%}')
            st.caption(f'{scored["model_version"]} · {scored["trees"]} trees')
            st.caption('Historical model estimate; not calibrated investment advice.')
    with c:
        with st.container(border=True):
            st.subheader('💡 Key Insights')
            st.metric('SHAP reference',f'{scored["baseline"]:.2%}')
            st.metric('Difference from reference',f'{(scored["probability"]-scored["baseline"])*100:+.2f} pp')
            top=scored['features'].nlargest(1,'abs_shap').iloc[0]
            st.write('Largest contribution:',feature_label(top['feature']))
            st.caption('Positive raises the model output; negative lowers it.')
    left,right=st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader('💰 Funding Analytics')
            first=original_dollars(record.get('first_round_amt_log'))
            st.metric('First-round amount',display(first,'dollars'))
            st.metric('Follow-on rounds within 12 months',display(record.get('follow_on_rounds_12m'),'integer'))
            st.metric('Follow-on funding within 12 months',display(original_dollars(record.get('follow_on_raised_12m_log')),'dollars'))
            st.caption('Derived from cutoff-safe model features, not an event-level funding history.')
    with right:
        with st.container(border=True):
            st.subheader('📊 Actual SHAP Feature Impact')
            explanation_chart(scored)
    if not existing:
        st.markdown('### 🕸️ Save this new startup to Neo4j (optional)')
        st.caption('Only your entered name, sector, and known geographic/hub flags are stored. This does not create founder/investor relationships or validate the company independently.')
        if st.button('Save Startup to Neo4j', key='save_new_to_neo4j'):
            config=neo4j_config()
            if not all(config.get(k) for k in ('uri','username','password')):
                st.error('Configure Neo4j in .streamlit/secrets.toml before saving.')
            else:
                try:
                    saved_id=save_new_startup(record,config)
                    if 'saved_new_ids' not in st.session_state: st.session_state['saved_new_ids']=set()
                    st.session_state['saved_new_ids'].add(saved_id)
                    st.success(f'Saved {saved_id} to Neo4j. The live graph will appear below.')
                except Exception as exc: st.error(f'Could not save to Neo4j: {type(exc).__name__}: {exc}')
    left,right=st.columns(2)
    with left:
        with st.container(border=True): graph_panel(record.get('id','new:unsaved'))
    with right:
        with st.container(border=True):
            st.subheader('👥 Similar Companies')
            sector=record.get('sector')
            peers=companies[companies['sector'].eq(sector) & companies['id'].ne(record.get('id'))].head(8)
            if peers.empty: st.info('No matching historical companies in this sector.')
            else:
                st.dataframe(peers[['id','sector','is_usa','first_round_amt_log','follow_on_rounds_12m']].rename(columns=feature_label).fillna('Unavailable'),hide_index=True,use_container_width=True)
                st.caption('Historical records only; no invented outcomes.')
    with st.expander('🔬 Full model feature values and SHAP contributions'):
        view=scored['features'][['feature','feature_value','shap_value']].copy()
        view['feature_value'] = view.apply(lambda row: ('True' if float(row['feature_value']) == 1 else 'False' if float(row['feature_value']) == 0 else 'Unavailable') if row['feature'] in BOOLEAN_FEATURES and pd.notna(row['feature_value']) else display(row['feature_value']), axis=1)
        st.dataframe(readable_features(view),hide_index=True,use_container_width=True)
        st.download_button('Download SHAP contributions CSV',view.to_csv(index=False),file_name=f'{record.get("id","new")}_shap.csv',mime='text/csv')
    if not existing:
        with st.expander('🧪 Verify the exact submitted model inputs'):
            inputs = {k: record.get(k, np.nan) for k in INPUT_TRAITS}
            st.dataframe(pd.DataFrame([inputs]).T.rename(columns={0:'Submitted value'}),use_container_width=True)
            st.caption('Funding features are shown in log1p units here. This is the actual feature representation passed to the US17 preprocessor.')
    show_champion_additions(record)


# Frozen champion results are additional panels; original historical dataset,
# company names, US23 prediction, SHAP, funding analytics and Neo4j stay intact.
@st.cache_data(show_spinner=False)
def sector_stability_table():
    return pd.read_csv(Path(__file__).resolve().parent / 'data/stability_by_sector_v1.csv')

def show_champion_additions(record):
    # Historical sector stability is descriptive and independent of the RF predictor.
    st.markdown('## 🕰️ Long-term Sector Stability')
    try:
        stability=sector_stability_table()
        sector=str(record.get('sector') or '').strip().casefold()
        match=stability[stability['sector'].astype(str).str.strip().str.casefold()==sector]
        if match.empty:
            st.info('Nine-year stability data is unavailable for this sector.')
            return
        row=match.iloc[0]
        reliable=str(row.get('reliable_at_9y','')).strip().casefold() in ('yes','true','1')
        if not reliable:
            st.warning('This sector has an unreliable nine-year stability sample.')
        st.metric('Still open at 9 years',f'{float(row["still_open_at_9y"]):.1f}%')
        st.caption('Historical sector survival, not the Random Forest exit prediction.')
    except Exception as exc:
        st.warning(f'Sector stability unavailable: {exc}')


# End-user feature dictionary; model keys remain unchanged internally.
FEATURE_INFO = {
    'sector': ('Sector', 'Industry category assigned to the startup.'),
    'hub_density': ('Startup Hub Density', 'Precomputed density of startups in the company’s geographic hub at the scoring cutoff.'),
    'is_hub': ('Located in a Startup Hub', 'Whether the company is classified as being in a startup hub.'),
    'is_usa': ('Located in the USA', 'Whether the company is based in the United States.'),
    'location_known': ('Location Known', 'Whether location information is known at the scoring cutoff.'),
    'follow_on_rounds_12m': ('Follow-On Rounds (12 Months)', 'Number of follow-on funding rounds within the defined 12-month observation window.'),
    'first_round_amt_log': ('First-Round Funding Amount (USD)', 'Enter actual dollars (e.g., 3000000). Converted to log1p internally for scoring.'),
    'first_round_disclosed': ('First-Round Amount Disclosed', 'Whether the first-round funding amount is known or disclosed.'),
    'early_investor_breadth': ('Early Investor Breadth', 'Precomputed breadth/count of early investors under the project feature definition.'),
    'follow_on_raised_12m_log': ('Follow-On Funding (12 Months, USD)', 'Enter actual dollars (e.g., 1000000). Converted to log1p internally.'),
    'has_pre_a_seed': ('Pre-Series-A Seed Funding', 'Whether a qualifying seed round occurred before Series A under the project definition.'),
    'founder_history_known': ('Founder History Known', 'Whether founder history information is available at the scoring cutoff.'),
    'early_investors_disclosed': ('Early Investors Disclosed', 'Whether early investor information is known or disclosed.'),
    'founder_prior_exit_asof': ('Founder Prior Exit', 'Whether a founder had a known prior exit by the scoring cutoff.'),
    'age_at_first_funding_yrs': ('Age at First Funding (Years)', 'Company age in years at its first funding event.'),
    'founded_known': ('Founding Date Known', 'Whether the company founding date is known.'),
    'company_name': ('Company Name', 'Name used to identify the startup.'),
    'id': ('Company ID', 'Unique company identifier in the historical dataset or a new user-created ID.'),
    'as_of': ('Scoring Cutoff', 'Date beyond which information must not be used for this prediction.'),
}

def feature_label(key):
    return FEATURE_INFO.get(str(key), (str(key).replace('_', ' ').title(), 'Project model feature.'))[0]

def feature_help(key):
    return FEATURE_INFO.get(str(key), ('', 'Project model feature.'))[1]

def readable_features(frame):
    frame = frame.copy()
    if 'feature' in frame.columns:
        frame['feature'] = frame['feature'].map(feature_label)
    return frame

def data_dictionary():
    st.markdown('### 📖 Data Dictionary')
    st.caption('Feature definitions for the user interface. The Random Forest continues to receive the original internal column names and numeric values.')
    rows = [{'Attribute': feature_label(k), 'Description': feature_help(k),
             'Input type': ('True / False' if k in BOOLEAN_FEATURES else 'Category' if k == 'sector' else 'Number' if k in INPUT_TRAITS else 'Text')}
            for k in dict.fromkeys(['company_name','id','as_of', *INPUT_TRAITS]) if k not in {'location_known','early_investors_disclosed','founded_known'}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption('Unknown means missing, not False. Enter funding amounts in USD; conversion to log1p is automatic. Availability flags are derived automatically, not entered manually.')

BOOLEAN_FEATURES = {'is_hub','is_usa','location_known','first_round_disclosed','has_pre_a_seed',
                    'early_investors_disclosed','founder_prior_exit_asof','founder_history_known','founded_known'}
KNOWN_FLAGS = {'location_known','first_round_disclosed','early_investors_disclosed','founder_history_known','founded_known'}

def new_startup_form():
    st.markdown('#### 📝 Assess a New Startup')
    
    with st.expander('📖 View Data Dictionary and feature explanations'):
        data_dictionary()
    with st.form('new_company'):
        name=st.text_input('Startup name',placeholder='My startup')
        sector=st.selectbox('Sector',sorted(companies['sector'].dropna().astype(str).unique().tolist()),help=feature_help('sector'))
        st.caption('Enter first-round and follow-on funding as US dollars (automatically converted to log1p). Enter follow-on rounds as a count. Blank numeric values are missing, not zero. The model uses only historically available US17 features.')
        values={'sector':sector}
        columns=st.columns(3)
        binary=BOOLEAN_FEATURES
        known_flags=KNOWN_FLAGS
        for i,key in enumerate(INPUT_TRAITS):
            if key=='sector' or key in KNOWN_FLAGS:continue
            with columns[i%3]:
                if key in binary:
                    chosen=st.selectbox(feature_label(key), ['False','True'] if key in known_flags else ['Unknown','False','True'],
                                        key=f'new_{key}', help=feature_help(key))
                    values[key]={'Unknown': np.nan, 'False': 0, 'True': 1}[chosen]
                else:
                    entered=st.text_input(feature_label(key),placeholder='Leave blank if unknown',key=f'new_{key}',help=feature_help(key))
                    try: values[key]=float(entered) if entered.strip() else np.nan
                    except ValueError: values[key]='INVALID'
        submit=st.form_submit_button('Score Startup (Tuned Random Forest)',type='primary')
    if submit:
        if not name.strip(): st.error('Enter a startup name.');return
        if 'INVALID' in values.values(): st.error('Numeric feature fields must contain valid numbers.');return
        # Accept dollar amounts from the user and convert them to model features.
        # Never pass raw USD directly into log-transformed training columns.
        limits = {'hub_density':(0,8), 'follow_on_rounds_12m':(0,4),
                  'early_investor_breadth':(0,23), 'age_at_first_funding_yrs':(0,50)}
        for field,(lo,hi) in limits.items():
            v=values.get(field,np.nan)
            if pd.notna(v) and (not np.isfinite(v) or v < lo or v > hi):
                st.error(f'{feature_label(field)} must be between {lo} and {hi}.');return
        for field in ('follow_on_rounds_12m','early_investor_breadth'):
            v=values.get(field,np.nan)
            if pd.notna(v) and v != int(v):
                st.error(f'{feature_label(field)} must be a whole number.');return
        for field in ('first_round_amt_log','follow_on_raised_12m_log'):
            v=values.get(field,np.nan)
            if pd.notna(v):
                if not np.isfinite(v) or v < 0:
                    st.error(f'{feature_label(field)} must be a nonnegative dollar amount.');return
                values[field]=float(np.log1p(v))
        # Known flags must reflect the presence of corresponding fields.
        values['location_known'] = int(any(pd.notna(values.get(k,np.nan)) for k in ('hub_density','is_hub','is_usa')))
        values['first_round_disclosed'] = int(pd.notna(values.get('first_round_amt_log',np.nan)))
        values['early_investors_disclosed'] = int(pd.notna(values.get('early_investor_breadth',np.nan)))
        values['founder_history_known'] = int(pd.notna(values.get('founder_prior_exit_asof',np.nan)))
        values['founded_known'] = int(pd.notna(values.get('age_at_first_funding_yrs',np.nan)))
        # US17 requires all location fields to be supplied together, or all missing.
        geo=('hub_density','is_hub','is_usa')
        if any(pd.notna(values.get(k,np.nan)) for k in geo) and not all(pd.notna(values.get(k,np.nan)) for k in geo):
            st.error('For the original Random Forest, provide Hub Density, Startup Hub and USA together, or leave all three unknown.');return
        values.update({'id':'new:' + uuid.uuid4().hex[:16],'company_name':name.strip(),'as_of':'User-supplied cutoff'})
        try:
            scored=score_company(values,bundle)
            st.session_state['last_record']=values
            st.session_state['last_scored']=scored
            st.session_state['last_existing']=False
            st.session_state['last_input_signature']=tuple((k,str(v)) for k,v in sorted(values.items()) if k not in ('id','company_name'))
        except Exception as e: st.error(f'Scoring rejected: {e}')


company_name_lookup = dict(zip(companies['id'], companies['company_name']))

def existing_form():
    st.markdown('#### 🔎 Analyze an Existing Startup')
    st.caption('Search real historical companies by name or company ID. Names are joined from objects_clean.csv.')
    sector_options=['All sectors']+sorted(companies['sector'].dropna().astype(str).unique().tolist())
    selected_sector=st.selectbox('Sector filter',sector_options)
    subset=companies if selected_sector=='All sectors' else companies[companies['sector']==selected_sector]
    query=st.text_input('Search company name or ID',placeholder='e.g., Payoneer or c:1101')
    if query.strip():
        mask=subset['id'].str.contains(query.strip(),case=False,regex=False) | subset['company_name'].fillna('').str.contains(query.strip(),case=False,regex=False)
        subset=subset[mask]
    if subset.empty:st.warning('No matching real company IDs.');return
    selected=st.selectbox('Company',subset['id'].tolist(),index=0,format_func=lambda cid: f"{company_name_lookup.get(cid, 'Unavailable')} ({cid})")
    if st.button('Analyze Company →',type='primary'):
        rec=companies.loc[companies['id'].eq(selected)].iloc[0].to_dict()
        try:
            scored=score_company(rec,bundle)
            st.session_state['last_record']=rec
            st.session_state['last_scored']=scored
            st.session_state['last_existing']=True
        except Exception as e:st.error(f'Unable to score company {selected}: {e}')

with st.sidebar:
    st.markdown('## 🚀 Data Success')
    page=st.radio('Navigation',['🏠 Dashboard','📊 Company Analysis','📝 Startup Assessment','🕸️ Knowledge Graph','👥 Similar Companies','💼 Investor Insights','📖 Data Dictionary','ℹ️ About'],label_visibility='collapsed')
    st.divider()
    st.caption('SPRINT 3 · REAL US20 DATA')
    st.caption('Tuned Random Forest v2 · actual SHAP')
    cfg=neo4j_config()
    st.caption('Neo4j: configured' if all(cfg.get(k) for k in ('uri','username','password')) else 'Neo4j: awaiting credentials')

st.markdown('# 🚀 Unicorn Forecasters')
st.caption('From Data to Smarter Investment Decisions · integrated historical model demonstration')

if page=='🏠 Dashboard':
    with st.container(border=True):
        st.subheader('🏢 Analyze a Startup')
        mode=st.radio('Analysis type',['Existing Company','New Startup'],horizontal=True)
        if mode=='Existing Company':existing_form()
        else:new_startup_form()
    if 'last_scored' in st.session_state:overview(st.session_state['last_record'],st.session_state['last_scored'],st.session_state['last_existing'])
    else:st.info('Select a real company ID and click Analyze Company to see the saved model, SHAP, and Neo4j panels.')
elif page=='📝 Startup Assessment':
    new_startup_form()
    if 'last_scored' in st.session_state and not st.session_state['last_existing']:overview(st.session_state['last_record'],st.session_state['last_scored'],False)
elif page=='📊 Company Analysis':
    existing_form()
    if 'last_scored' in st.session_state:overview(st.session_state['last_record'],st.session_state['last_scored'],st.session_state['last_existing'])
elif page=='🕸️ Knowledge Graph':
    st.subheader('Knowledge Graph — live Neo4j')
    graph_panel(st.session_state.get('last_record',{}).get('id',companies.iloc[0]['id']))
elif page=='👥 Similar Companies':
    st.subheader('Similar Companies — actual US20 records')
    sector=st.selectbox('Sector',sorted(companies['sector'].dropna().unique()))
    st.dataframe(companies.loc[companies.sector.eq(sector),['id','sector','is_usa','hub_density','first_round_amt_log','follow_on_rounds_12m']].head(100).rename(columns=feature_label).fillna('Unavailable'),hide_index=True,use_container_width=True)
elif page=='📖 Data Dictionary':
    data_dictionary()
elif page=='💼 Investor Insights':
    st.subheader('Historical Startup Feature Insights')
    st.markdown('### Data Completeness by Feature')
    st.image(str(Path(__file__).parent / 'assets' / 'data_completeness_by_feature.png'), use_container_width=True)
    st.caption('Historical US20 training dataset (6,105 records). Bars show the share of missing values for each feature.')
    st.markdown('### Sector-Specific Startup Volume by Year')
    st.image(str(Path(__file__).parent / 'assets' / 'sector_specific_startup_volume_by_year.png'), use_container_width=True)
    st.caption('Top eight named sectors by observation year (t0_year), not company founding year. Historical cohort counts, not market-wide totals.')
    st.markdown('### Early Investor Breadth by Sector')
    st.info('This dataset contains early-investor feature counts, not investor names or investment transactions.')
    df=companies[['sector','early_investor_breadth']].dropna()
    grouped=df.groupby('sector',as_index=False).agg(mean_early_investors=('early_investor_breadth','mean'),companies=('early_investor_breadth','size'))
    fig=px.bar(grouped.sort_values('mean_early_investors',ascending=False).head(15),x='sector',y='mean_early_investors',title='Mean early investor breadth by sector')
    # Investor Insights: readable black labels and titles on the light background.
    fig.update_layout(
        paper_bgcolor='#FFFFFF',
        plot_bgcolor='#FFFFFF',
        font=dict(family='Arial, sans-serif', size=15, color='#000000'),
        title=dict(font=dict(family='Arial Black, Arial, sans-serif', size=21, color='#000000')),
        xaxis=dict(
            title=dict(text='Sector', font=dict(family='Arial Black, Arial, sans-serif', size=17, color='#000000')),
            tickfont=dict(family='Arial Black, Arial, sans-serif', size=12, color='#000000'),
            linecolor='#000000',
            tickangle=-35,
            automargin=True,
        ),
        yaxis=dict(
            title=dict(text='Mean Early Investors', font=dict(family='Arial Black, Arial, sans-serif', size=17, color='#000000')),
            tickfont=dict(family='Arial, sans-serif', size=14, color='#000000'),
            gridcolor='#DCE3ED',
            linecolor='#000000',
            automargin=True,
        ),
        margin=dict(l=35, r=20, t=65, b=100),
        height=520,
    )
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(grouped,hide_index=True,use_container_width=True)

else:
    st.subheader("About the Startup Success Prediction Dashboard")

    st.write("""
    Our interactive MVP combines **Machine Learning, Explainable AI,
    and Knowledge Graph technology** to provide data-driven insights
    into startup success potential.

    **Predictive Analytics:** A tuned Random Forest v2 model analyzes
    startup characteristics such as funding history, industry, location,
    and founder-related information to estimate success probabilities.

    **Explainable AI:** SHAP TreeExplainer helps users understand which
    features contribute positively or negatively to each prediction.

    **Knowledge Graph Integration:** Neo4j visualizes available
    relationships between startups and their business characteristics.

    **Interactive Dashboard:** Built with Streamlit, the platform
    allows users to explore existing companies, evaluate new startups,
    and analyze historical trends.

    **Data Foundation:** The system uses historical training features
    from 6,105 startups.
    """)

    st.info("""
    **Research Prototype:** This dashboard uses a provisional
    Random Forest v2 model trained on historical data.
    Predictions support investment analysis but do not guarantee
    startup success. Independent held-out validation is still required.
    """)
