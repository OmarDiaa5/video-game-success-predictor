"""Neon arcade look for the Streamlit app: CSS, a Plotly template and a few HTML blocks."""
import html

import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

CYAN, MAGENTA, LIME, AMBER, CORAL, VIOLET = "#22d3ee", "#e040fb", "#a3e635", "#fbbf24", "#fb7185", "#8b5cf6"
COLORWAY = [CYAN, MAGENTA, LIME, AMBER, VIOLET, CORAL, "#60a5fa", "#2dd4bf", "#f472b6", "#facc15"]
TEXT, MUTED, GRID = "#e6e8f5", "#8f93b8", "rgba(143,147,184,0.14)"
NEON_SCALE = [[0, "#13122b"], [0.5, "#5b21b6"], [1, CYAN]]

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@600;800&family=Chakra+Petch:wght@400;500;600;700&display=swap');

:root { --cyan:#22d3ee; --mag:#e040fb; --lime:#a3e635; --coral:#fb7185; --panel:rgba(19,18,43,.72);
        --line:rgba(34,211,238,.22); --muted:#8f93b8; }

html, body, [class*="css"], .stMarkdown, p, label, input, textarea, button, li, td, th {
  font-family: 'Chakra Petch', system-ui, sans-serif !important; }
h1, h2, h3, h4 { font-family: 'Orbitron', sans-serif !important; letter-spacing: .04em; }
h2, h3 { font-size: 1.15rem !important; text-transform: uppercase; color: #f1f2ff;
         border-left: 3px solid var(--cyan); padding-left: .65rem !important; margin-top: 1.6rem !important; }

/* background: deep space with two glows and a faint grid */
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(224,64,251,.16), transparent 60%),
    radial-gradient(800px 500px at -10% 10%, rgba(34,211,238,.13), transparent 60%),
    linear-gradient(rgba(143,147,184,.045) 1px, transparent 1px) 0 0/44px 44px,
    linear-gradient(90deg, rgba(143,147,184,.045) 1px, transparent 1px) 0 0/44px 44px,
    #07070f; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }

/* sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #0d0c22 0%, #08081a 100%);
                            border-right: 1px solid var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .3rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .55rem .8rem; border-radius: 10px; border: 1px solid transparent; transition: all .18s ease;
  width: 100%; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(34,211,238,.07); border-color: var(--line); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg, rgba(34,211,238,.18), rgba(224,64,251,.10));
  border-color: rgba(34,211,238,.55); box-shadow: 0 0 18px rgba(34,211,238,.18); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff; font-weight: 700; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
.brand { display:flex; align-items:center; gap:.7rem; margin:.2rem 0 1.4rem; }
.brand .logo { width:42px; height:42px; border-radius:12px; display:grid; place-items:center; font-size:1.35rem;
  background: linear-gradient(135deg, var(--cyan), var(--mag)); box-shadow: 0 0 22px rgba(224,64,251,.45); }
.brand .name { font-family:'Orbitron',sans-serif; font-weight:800; font-size:.95rem; line-height:1.15; color:#fff; }
.brand .name span { display:block; font-family:'Chakra Petch',sans-serif; font-weight:500; font-size:.72rem;
  color:var(--muted); letter-spacing:.18em; text-transform:uppercase; }
.side-foot { margin-top:1.4rem; padding:.8rem; border:1px dashed var(--line); border-radius:12px;
  font-size:.78rem; color:var(--muted); }
.side-foot b { color: var(--lime); }

/* hero */
.hero { position:relative; overflow:hidden; padding:1.8rem 2rem; margin-bottom:1.4rem; border-radius:20px;
  background: linear-gradient(120deg, rgba(34,211,238,.10), rgba(139,92,246,.10) 55%, rgba(224,64,251,.14));
  border:1px solid var(--line); box-shadow: inset 0 0 60px rgba(34,211,238,.05), 0 10px 40px rgba(0,0,0,.35); }
.hero::after { content:""; position:absolute; inset:0; pointer-events:none;
  background: repeating-linear-gradient(0deg, rgba(255,255,255,.025) 0 1px, transparent 1px 4px); }
.hero .kicker { font-size:.78rem; letter-spacing:.28em; text-transform:uppercase; color:var(--cyan); font-weight:600; }
.hero h1 { margin:.35rem 0 .5rem !important; padding:0 !important; border:0 !important; text-transform:none;
  font-size: clamp(1.7rem, 3.4vw, 2.7rem) !important; line-height:1.1 !important;
  background: linear-gradient(90deg, #fff 0%, #a5f3fc 45%, #f0abfc 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.hero p { color:#c4c7e4; max-width: 70ch; margin:0; font-size:1.02rem; line-height:1.55; }
.chips { display:flex; flex-wrap:wrap; gap:.45rem; margin-top:1rem; }
.chip { font-size:.75rem; padding:.28rem .7rem; border-radius:999px; border:1px solid var(--line);
  color:#d6f8fd; background:rgba(34,211,238,.06); letter-spacing:.05em; }

/* metric cards */
[data-testid="stMetric"] { background: var(--panel); border:1px solid var(--line); border-radius:16px;
  padding: 1rem 1.15rem; position:relative; overflow:hidden; transition: transform .18s ease, box-shadow .18s ease; }
[data-testid="stMetric"]::before { content:""; position:absolute; left:0; top:0; height:3px; width:100%;
  background: linear-gradient(90deg, var(--cyan), var(--mag)); }
[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 0 26px rgba(34,211,238,.16); }
[data-testid="stMetricLabel"] p { text-transform:uppercase; letter-spacing:.14em; font-size:.72rem !important;
  color: var(--muted) !important; }
[data-testid="stMetricValue"] { font-family:'Orbitron',sans-serif !important; font-weight:800;
  font-size: 1.55rem !important; color:#fff; text-shadow: 0 0 18px rgba(34,211,238,.35); }

/* verdict card on the predict page */
.verdict { border-radius:20px; padding:1.4rem 1.6rem; margin:.4rem 0 1rem; display:flex; align-items:center;
  gap:1.6rem; flex-wrap:wrap; border:1px solid; }
.verdict.hit { border-color: rgba(163,230,53,.6); background: linear-gradient(110deg, rgba(163,230,53,.16), rgba(34,211,238,.06));
  box-shadow: 0 0 40px rgba(163,230,53,.18); }
.verdict.miss { border-color: rgba(251,113,133,.5); background: linear-gradient(110deg, rgba(251,113,133,.14), rgba(139,92,246,.06)); }
.verdict .tag { font-family:'Orbitron',sans-serif; font-weight:800; font-size:2rem; letter-spacing:.06em; }
.verdict.hit .tag { color: var(--lime); text-shadow: 0 0 22px rgba(163,230,53,.6); }
.verdict.miss .tag { color: var(--coral); text-shadow: 0 0 22px rgba(251,113,133,.5); }
.verdict .game { color:#fff; font-weight:700; font-size:1.1rem; }
.verdict .sub { color: var(--muted); font-size:.85rem; }
.bar { height:10px; border-radius:999px; background:rgba(255,255,255,.08); overflow:hidden; min-width:220px; flex:1; }
.bar > div { height:100%; border-radius:999px; background: linear-gradient(90deg, var(--cyan), var(--mag));
  box-shadow: 0 0 14px rgba(224,64,251,.6); }

/* buttons */
.stButton > button, .stDownloadButton > button { border-radius: 12px; font-weight:700; letter-spacing:.08em;
  text-transform: uppercase; border:1px solid var(--line); transition: all .18s ease; }
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, var(--cyan), var(--mag)) !important; color:#07070f !important; border:0 !important;
  box-shadow: 0 0 24px rgba(224,64,251,.35); padding: .6rem 2.2rem; }
.stButton > button[kind="primary"] p, [data-testid="stBaseButton-primary"] p { color:#07070f !important; font-weight:800; }
.stButton > button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
  transform: translateY(-1px); box-shadow: 0 0 34px rgba(34,211,238,.55); }

/* tabs */
.stTabs [data-baseweb="tab-list"] { gap:.4rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding:.5rem 1.1rem; font-weight:600;
  letter-spacing:.06em; text-transform:uppercase; font-size:.85rem; }
.stTabs [aria-selected="true"] { background: rgba(34,211,238,.1); color: var(--cyan) !important; }

/* panels: charts, tables, expanders, forms */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"], [data-testid="stExpander"] details,
[data-testid="stImage"] { background: var(--panel); border:1px solid rgba(143,147,184,.16); border-radius:16px; }
[data-testid="stPlotlyChart"] { padding: .4rem .5rem; }
[data-testid="stDataFrame"] { padding: .3rem; }
[data-testid="stExpander"] summary p { font-weight:700; letter-spacing:.05em; }
[data-baseweb="select"] > div, [data-baseweb="input"] > div, .stNumberInput input, .stTextInput input {
  border-radius: 10px !important; }
[data-testid="stAlert"] { border-radius: 14px; }
[data-baseweb="tag"] { background: rgba(34,211,238,.14) !important; border:1px solid rgba(34,211,238,.45); border-radius:8px !important; }
[data-baseweb="tag"] span, [data-baseweb="tag"] svg { color:#a5f3fc !important; fill:#a5f3fc !important; }
[data-testid="stCaptionContainer"] { color: var(--muted); }

/* demo game cards */
.dcard { border:1px solid rgba(143,147,184,.18); background: var(--panel); border-radius:14px;
  padding:.7rem .95rem; margin-top:.55rem; transition: all .18s ease; }
.dcard.sel { border-color: rgba(34,211,238,.75); box-shadow: 0 0 20px rgba(34,211,238,.22); }
.dcard .t { font-weight:700; color:#fff; font-size:1rem; line-height:1.25; }
.dcard .m { font-size:.78rem; color:var(--muted); margin:.15rem 0 .45rem; }
.badge { display:inline-block; font-size:.68rem; font-weight:700; letter-spacing:.07em; text-transform:uppercase;
  padding:.12rem .55rem; border-radius:999px; margin:0 .3rem .2rem 0; border:1px solid; }
.badge.ok { color:var(--lime); border-color:rgba(163,230,53,.55); background:rgba(163,230,53,.10); }
.badge.bad { color:var(--coral); border-color:rgba(251,113,133,.55); background:rgba(251,113,133,.10); }
.badge.what { color:#f0abfc; border-color:rgba(224,64,251,.55); background:rgba(224,64,251,.10); }
.badge.info { color:#a5f3fc; border-color:var(--line); background:rgba(34,211,238,.06); }
.scoreline { display:flex; flex-wrap:wrap; gap:1.4rem; align-items:baseline; padding:.9rem 1.2rem; margin-bottom:.6rem;
  border:1px solid var(--line); border-radius:16px; background: var(--panel); }
.scoreline .big { font-family:'Orbitron',sans-serif; font-weight:800; font-size:1.5rem; color:#fff;
  text-shadow:0 0 18px rgba(34,211,238,.35); }
.scoreline .sm { color:var(--muted); font-size:.85rem; }

@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
"""


def setup():
    """Inject the CSS and make the neon Plotly template the default."""
    st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
    tpl = go.layout.Template(pio.templates["plotly_dark"])
    tpl.layout.update(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", colorway=COLORWAY,
        font=dict(family="Chakra Petch, sans-serif", color=TEXT, size=13),
        title=dict(font=dict(family="Orbitron, sans-serif", size=15, color="#f1f2ff"), x=0.01),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="#13122b", bordercolor=CYAN, font=dict(family="Chakra Petch", color=TEXT)),
        margin=dict(l=10, r=10, t=50, b=10), colorscale=dict(sequential=NEON_SCALE))
    pio.templates["arcade"] = tpl
    pio.templates.default = "arcade"
    px.defaults.template = "arcade"
    px.defaults.color_discrete_sequence = COLORWAY
    px.defaults.color_continuous_scale = NEON_SCALE


def brand():
    st.sidebar.markdown('<div class="brand"><div class="logo">🎮</div><div class="name">GAME SUCCESS'
                        '<span>Predictor · v1</span></div></div>', unsafe_allow_html=True)


def side_footer(text: str):
    st.sidebar.markdown(f'<div class="side-foot">{text}</div>', unsafe_allow_html=True)


def hero(kicker: str, title: str, body: str = "", chips: list[str] | None = None):
    chip_html = "".join(f'<span class="chip">{html.escape(c)}</span>' for c in chips or [])
    st.markdown(f'<div class="hero"><div class="kicker">{html.escape(kicker)}</div><h1>{html.escape(title)}</h1>'
                f'{f"<p>{body}</p>" if body else ""}{f"<div class=chips>{chip_html}</div>" if chips else ""}</div>',
                unsafe_allow_html=True)


def verdict(game: str, is_hit: bool, proba: float, threshold: float, sales: float):
    cls, tag = ("hit", "HIT") if is_hit else ("miss", "NO HIT")
    st.markdown(
        f'<div class="verdict {cls}"><div class="tag">{tag}</div>'
        f'<div><div class="game">{html.escape(str(game))}</div>'
        f'<div class="sub">{proba:.0%} hit chance · threshold {threshold:.2f} · ~{sales:.2f}M copies</div></div>'
        f'<div class="bar"><div style="width:{max(proba, 0.02) * 100:.1f}%"></div></div></div>',
        unsafe_allow_html=True)


def demo_card(title: str, meta: str, badges: list[tuple[str, str]], selected: bool = False):
    """One demo game card. `badges` is a list of (css class, text) pairs."""
    b = "".join(f'<span class="badge {cls}">{html.escape(txt)}</span>' for cls, txt in badges)
    st.markdown(f'<div class="dcard{" sel" if selected else ""}"><div class="t">{html.escape(title)}</div>'
                f'<div class="m">{html.escape(meta)}</div>{b}</div>', unsafe_allow_html=True)


def scoreline(big: str, parts: list[str]):
    sm = "".join(f'<span class="sm">{p}</span>' for p in parts)
    st.markdown(f'<div class="scoreline"><span class="big">{html.escape(big)}</span>{sm}</div>', unsafe_allow_html=True)
