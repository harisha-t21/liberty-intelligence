import html
import json
import traceback
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Liberty Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# 1. DESIGN: one theme for the whole app
#    Fonts: Sora (headings) · Inter (text) · JetBrains Mono (numbers, code)
# ---------------------------------------------------------------------------

BOT_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' fill='none'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop stop-color='#ffffff'/><stop offset='1' stop-color='#f6c4ff'/></linearGradient></defs>"
    "<rect x='19' y='19' width='26' height='26' rx='7' stroke='url(#g)' stroke-width='2.6'/>"
    "<path d='M26 12v7M32 12v7M38 12v7M26 45v7M32 45v7M38 45v7M12 26h7M12 32h7M12 38h7"
    "M45 26h7M45 32h7M45 38h7' stroke='url(#g)' stroke-width='2.2' stroke-linecap='round'/>"
    "<path d='M32 24c.9 4.8 3.2 7.1 8 8-4.8.9-7.1 3.2-8 8-.9-4.8-3.2-7.1-8-8 4.8-.9 7.1-3.2 8-8z' "
    "fill='url(#g)'/></svg>"
)

USER_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64' fill='none'>"
    "<defs><linearGradient id='u' x1='0' y1='0' x2='1' y2='1'>"
    "<stop stop-color='#ffffff'/><stop offset='1' stop-color='#bfe9ff'/></linearGradient></defs>"
    "<circle cx='32' cy='24' r='9' stroke='url(#u)' stroke-width='2.8'/>"
    "<path d='M14 52c1.8-10.5 8.6-16 18-16s16.2 5.5 18 16' stroke='url(#u)' stroke-width='2.8' "
    "stroke-linecap='round'/>"
    "<path d='M50 11l2.2 4.3 4.3 2.2-4.3 2.2L50 24l-2.2-4.3-4.3-2.2 4.3-2.2z' fill='url(#u)'/></svg>"
)


def svg_uri(svg):
    return "data:image/svg+xml;utf8," + quote(svg)


THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --bg:#07040f; --surface:rgba(255,255,255,.04); --surface-2:rgba(255,255,255,.07);
  --line:rgba(255,255,255,.09); --line-2:rgba(255,255,255,.16);
  --text:#f1ecfa; --muted:#a99dc4; --dim:#7d7197;
  --violet:#8b5cf6; --magenta:#d946ef; --rose:#fb7185; --blue:#5b8cff; --cyan:#67e8f9;
  --glow:rgba(217,70,239,.35);
}

/* ---------- base ---------- */
.stApp{background:var(--bg); color:var(--text); font-family:'Inter',system-ui,sans-serif;}
.stApp::before{
  content:""; position:fixed; inset:-25%; z-index:0; pointer-events:none; filter:blur(50px);
  background:
    radial-gradient(38% 34% at 82% 12%, rgba(168,43,222,.42), transparent 70%),
    radial-gradient(36% 36% at 8% 88%, rgba(74,40,190,.45), transparent 70%),
    radial-gradient(28% 26% at 55% 55%, rgba(219,39,119,.16), transparent 70%);
  animation:drift 30s ease-in-out infinite alternate;
}
@keyframes drift{from{transform:translate3d(-2%,-1%,0) scale(1)} to{transform:translate3d(3%,2%,0) scale(1.08)}}
/* Keep Streamlit's own position:absolute on the container (it pins the layout to the
   viewport); forcing position:relative made the sidebar as tall as its content, so it could not scroll. */
[data-testid="stAppViewContainer"]{z-index:1;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu, footer{visibility:hidden;}
[data-testid="stAppDeployButton"], .stAppDeployButton{display:none !important;}
.block-container{max-width:1080px; padding-top:2.4rem; padding-bottom:8rem;}
h1,h2,h3{font-family:'Sora','Inter',system-ui,sans-serif !important; letter-spacing:-.02em;}
code, pre, [data-testid="stDataFrame"]{font-family:'JetBrains Mono',ui-monospace,monospace !important;}
::-webkit-scrollbar{width:10px;height:10px} ::-webkit-scrollbar-thumb{background:rgba(255,255,255,.14);border-radius:10px}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{background:rgba(14,8,28,.72); backdrop-filter:blur(18px); border-right:1px solid var(--line);}
.brand{display:flex; align-items:center; gap:12px; margin:4px 0 6px;}
.brand .mark{width:38px;height:38px;border-radius:12px;display:grid;place-items:center;
  background:linear-gradient(145deg,#7c3aed,#d946ef); box-shadow:0 0 24px -4px var(--glow); font-size:18px;}
.brand b{font-family:'Sora',sans-serif; font-size:17px; letter-spacing:-.01em;}
.brand small{display:block;color:var(--dim);font-size:11.5px;letter-spacing:.08em;text-transform:uppercase;}
.side-stats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:14px 0 6px;}
.side-stats div{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:10px 12px;}
.side-stats b{display:block;font:600 20px 'Sora',sans-serif;}
.side-stats span{color:var(--muted);font-size:11.5px;}

/* ---------- hero (empty state) ---------- */
.hero{position:relative; text-align:center; padding:10px 12px 0; min-height:0; isolation:isolate;
  display:flex; flex-direction:column; align-items:center; justify-content:center;}
.orb{position:absolute; z-index:-1; left:50%; top:50%; width:520px; height:520px; margin:-260px 0 0 -260px;
  filter:blur(20px); opacity:.72; pointer-events:none;}
.orb::before{content:""; position:absolute; inset:0; border-radius:50%;
  background:conic-gradient(from 0deg,#7c3aed,#d946ef,#fb7185,#5b8cff,#7c3aed);
  -webkit-mask:radial-gradient(farthest-side,transparent 56%,#000 63%,#000 73%,transparent 80%);
          mask:radial-gradient(farthest-side,transparent 56%,#000 63%,#000 73%,transparent 80%);
  animation:spin 26s linear infinite;}
@keyframes spin{to{transform:rotate(360deg)}}
.eyebrow{display:inline-block; font-size:11.5px; letter-spacing:.28em; text-transform:uppercase; color:#e6c8ff;
  padding:7px 14px; border:1px solid var(--line-2); border-radius:99px; background:rgba(255,255,255,.05);}
.hero h1{font-size:clamp(40px,6.4vw,76px); font-weight:700; line-height:1.05; margin:16px 0 10px;
  background:linear-gradient(100deg,#ffffff 8%,#efd9ff 40%,#ff9be5 72%,#a9b8ff 100%); background-size:200% auto;
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
  animation:shimmer 9s ease-in-out infinite alternate; filter:drop-shadow(0 6px 30px rgba(217,70,239,.35));}
@keyframes shimmer{to{background-position:100% center}}
.hero p{color:var(--muted); font-size:15.5px; line-height:1.65; max-width:760px; margin:0 auto;}
.hero p b{color:#f1ecfa; font-weight:600;}
.how{display:grid; grid-template-columns:repeat(3,1fr); gap:14px; max-width:900px; margin:22px auto 0;}
.how div{position:relative; text-align:left; padding:16px 18px 16px 52px; border-radius:16px; background:var(--surface);
  border:1px solid var(--line); backdrop-filter:blur(10px);}
.how i{position:absolute; left:16px; top:16px; width:26px; height:26px; border-radius:50%; font:600 13px 'Sora',sans-serif;
  display:flex; align-items:center; justify-content:center; color:#fff; background:linear-gradient(135deg,#8b5cf6,#d946ef);}
.how b{display:block; font:600 14px 'Sora',sans-serif; margin-bottom:4px;}
.how span{color:var(--muted); font-size:12.8px; line-height:1.5;}
@media(max-width:800px){.how{grid-template-columns:1fr;}}
.stats{display:flex; justify-content:center; gap:14px; flex-wrap:wrap; margin:34px 0 8px;}
.stat{min-width:150px; padding:14px 20px; border-radius:16px; background:var(--surface); border:1px solid var(--line);
  backdrop-filter:blur(10px);}
.stat b{display:block; font:600 26px 'Sora',sans-serif;}
.stat span{color:var(--muted); font-size:12.5px; letter-spacing:.04em;}
.try{color:var(--dim); font-size:12px; letter-spacing:.2em; text-transform:uppercase; text-align:center; margin:30px 0 12px;}

/* ---------- compact header (while chatting) ---------- */
.topbar{display:flex; align-items:baseline; gap:14px; margin-bottom:6px;}
.topbar h2{margin:0; font-size:26px; font-weight:700;
  background:linear-gradient(100deg,#fff,#f0c9ff 60%,#b6c4ff); -webkit-background-clip:text; background-clip:text;
  -webkit-text-fill-color:transparent;}
.topbar span{color:var(--dim); font-size:13px;}

/* ---------- buttons ---------- */
.stButton button{border-radius:14px; border:1px solid var(--line-2); background:var(--surface); color:var(--text);
  min-height:46px; transition:all .18s ease; font-family:'Inter',sans-serif;}
.stButton button:hover{border-color:rgba(217,70,239,.6); background:rgba(217,70,239,.1);
  box-shadow:0 0 28px -8px var(--glow); transform:translateY(-1px); color:#fff;}
.stButton button p{font-size:14px; text-align:left;}
.prompt button{min-height:72px; justify-content:flex-start; padding:12px 16px; height:auto;}
.prompt button [data-testid="stMarkdownContainer"]{width:100%;}
.prompt button p{white-space:normal !important; overflow:visible !important; text-overflow:clip !important; text-align:left !important; line-height:1.45;}

/* ---------- chat ---------- */
[data-testid="stChatMessage"]{background:var(--surface); border:1px solid var(--line); border-radius:22px;
  padding:18px 22px; gap:18px; margin-bottom:16px; backdrop-filter:blur(14px);
  box-shadow:0 18px 40px -26px rgba(0,0,0,.8);}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  flex-direction:row-reverse; width:84%; margin-left:auto;
  background:linear-gradient(135deg,rgba(60,100,255,.15),rgba(139,92,246,.13)); border-color:rgba(120,150,255,.28);}
[data-testid="stChatMessageAvatarAssistant"],[data-testid="stChatMessageAvatarUser"]{
  width:42px; height:42px; border-radius:14px; border:1px solid rgba(255,255,255,.22);}
[data-testid="stChatMessageAvatarAssistant"]{
  background:url("__BOT__") center/68% no-repeat, linear-gradient(145deg,#7c3aed,#d946ef) !important;
  box-shadow:0 0 26px -4px var(--glow);}
[data-testid="stChatMessageAvatarUser"]{
  background:url("__USER__") center/68% no-repeat, linear-gradient(145deg,#2f6bff,#22c1e6) !important;
  box-shadow:0 0 26px -6px rgba(60,160,255,.55);}
[data-testid="stChatMessageAvatarAssistant"] *,[data-testid="stChatMessageAvatarUser"] *{opacity:0 !important;}
.who{font-size:11px; letter-spacing:.2em; text-transform:uppercase; color:var(--dim); margin-bottom:6px;}
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li{font-size:15.5px; line-height:1.65;}

/* chat input */
[data-testid="stBottom"], [data-testid="stBottom"] > div{background:transparent !important;}
[data-testid="stBottom"]::before{content:""; position:absolute; inset:-30px 0 0; z-index:-1; pointer-events:none;
  background:linear-gradient(to top,var(--bg) 40%,transparent);}
[data-testid="stChatInput"]{border-radius:20px !important; background:rgba(20,12,38,.85) !important;
  border:1px solid var(--line-2) !important; backdrop-filter:blur(16px);
  box-shadow:0 0 0 1px rgba(255,255,255,.02), 0 20px 50px -20px rgba(168,43,222,.55);}
[data-testid="stChatInput"]:focus-within{border-color:rgba(217,70,239,.7) !important;
  box-shadow:0 0 0 3px rgba(217,70,239,.16), 0 20px 50px -18px rgba(217,70,239,.7);}
[data-testid="stChatInput"] textarea{font-family:'Inter',sans-serif; font-size:15.5px;}

/* ---------- answer details ---------- */
.chips{display:flex; flex-wrap:wrap; gap:8px; margin:4px 0 14px;}
.chip{font:500 12px 'JetBrains Mono',monospace; padding:5px 10px; border-radius:99px; color:#e8dcff;
  background:rgba(139,92,246,.16); border:1px solid rgba(167,139,250,.28);}
.chip.cy{color:#c9f6ff; background:rgba(34,193,230,.12); border-color:rgba(103,232,249,.3);}
.chip.mg{color:#ffd3f6; background:rgba(217,70,239,.14); border-color:rgba(240,150,255,.3);}
.chip.gr{color:#d3d0e3; background:rgba(255,255,255,.06); border-color:var(--line-2);}
.evi{background:rgba(255,255,255,.035); border:1px solid var(--line); border-radius:16px; padding:14px 16px; margin-bottom:12px;}
.evi .chips{margin:0 0 10px;}
.evi-text{color:#d9d0ec; font-size:14px; line-height:1.6;}

[data-baseweb="tab-list"]{gap:6px; border-bottom:1px solid var(--line);}
[data-baseweb="tab-border"]{display:none;}
button[role="tab"]{border-radius:10px 10px 0 0; padding:8px 14px; color:var(--muted);}
button[role="tab"][aria-selected="true"]{color:#fff; background:rgba(139,92,246,.14);}
[data-baseweb="tab-highlight"]{background:linear-gradient(90deg,var(--violet),var(--magenta)) !important; height:2px;}
[data-testid="stExpander"]{border:1px solid var(--line) !important; border-radius:14px !important; background:rgba(255,255,255,.03);}
[data-testid="stExpander"] summary{font-size:14px;}
[data-testid="stCode"] pre, .stCodeBlock{border-radius:12px;}
[data-testid="stAlert"]{border-radius:14px;}

@media (max-width:760px){
  [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){width:100%;}
  .orb{width:240px;height:240px;margin:-120px 0 0 -120px;}
}
@media (prefers-reduced-motion:reduce){
  .stApp::before,.orb,.hero h1{animation:none !important;}
}
</style>
"""

st.markdown(
    THEME_CSS.replace("__BOT__", svg_uri(BOT_SVG)).replace("__USER__", svg_uri(USER_SVG)),
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. LOADING ANIMATION (shown while the answer is being prepared)
# ---------------------------------------------------------------------------

LOADER = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;background:transparent;font-family:Inter,system-ui,sans-serif;color:#f1ecfa;overflow:hidden}
.wrap{display:flex;align-items:center;gap:22px;height:96px;padding:0 2px}
.core{position:relative;width:68px;height:68px;flex:none}
.ring{position:absolute;inset:0;border-radius:50%;
 background:conic-gradient(from 0deg,#7c3aed,#d946ef,#fb7185,#5b8cff,#7c3aed);
 -webkit-mask:radial-gradient(farthest-side,transparent 60%,#000 63%);
         mask:radial-gradient(farthest-side,transparent 60%,#000 63%);
 animation:spin 1.7s linear infinite;filter:drop-shadow(0 0 10px rgba(217,70,239,.7))}
.ring.b{inset:11px;animation-duration:2.5s;animation-direction:reverse;opacity:.7}
.dot{position:absolute;left:50%;top:50%;width:12px;height:12px;margin:-6px;border-radius:50%;background:#fff;
 box-shadow:0 0 20px 5px rgba(217,70,239,.8);animation:pulse 1.4s ease-in-out infinite}
.txt{flex:1;min-width:0}
.step{font:600 15.5px Sora,Inter,system-ui,sans-serif;letter-spacing:-.005em;min-height:22px}
.step span{background:linear-gradient(100deg,#fff 20%,#ff9be5 50%,#fff 80%);background-size:220% auto;
 -webkit-background-clip:text;background-clip:text;-webkit-text-fill-color:transparent;animation:sheen 2.2s linear infinite}
.sub{font-size:12.5px;color:#a99dc4;margin-top:3px}
.track{display:flex;gap:6px;margin-top:11px;max-width:420px}
.seg{flex:1;height:4px;border-radius:4px;background:rgba(255,255,255,.1);position:relative;overflow:hidden}
.seg i{position:absolute;inset:0;transform:translateX(-101%);background:linear-gradient(90deg,#7c3aed,#d946ef)}
.seg.on i{transform:none;transition:transform 1.1s ease}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes pulse{50%{transform:scale(.55);opacity:.6}}
@keyframes sheen{to{background-position:-220% center}}
@media(prefers-reduced-motion:reduce){.ring,.dot,.step span{animation:none}}
</style></head><body>
<div class="wrap" role="status" aria-live="polite">
 <div class="core"><div class="ring"></div><div class="ring b"></div><div class="dot"></div></div>
 <div class="txt">
  <div class="step"><span id="s">Understanding your question…</span></div>
  <div class="sub">Answers are built from your Liberty data, with exact numbers and sources.</div>
  <div class="track"><div class="seg"><i></i></div><div class="seg"><i></i></div><div class="seg"><i></i></div><div class="seg"><i></i></div></div>
 </div>
</div>
<script>
const steps=["Understanding your question…","Searching Liberty records…","Looking up exact table values…","Composing a sourced answer…"];
const segs=[...document.querySelectorAll('.seg')],label=document.getElementById('s');let n=0;
function tick(){segs.forEach((g,i)=>g.classList.toggle('on',i<=n));label.textContent=steps[n];n=(n+1)%(steps.length+1);
 if(n===0){segs.forEach(g=>g.classList.remove('on'))}}
tick();setInterval(()=>{if(n>=steps.length){n=3}tick()},1900);
</script></body></html>"""

# ---------------------------------------------------------------------------
# 3. DATA (same logic as before)
# ---------------------------------------------------------------------------


@st.cache_data
def inventory():
    rows = [
        json.loads(line)
        for line in (ROOT / "rag_json/all_chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    files = {}
    for row in rows:
        m = row["metadata"]
        name = m["source_file"]
        item = files.setdefault(
            name,
            {
                "File": name,
                "Macro": "",
                "Corner": m.get("process_corner"),
                "Temperature (°C)": m.get("temperature_c"),
                "Voltage (V)": m.get("voltage_v"),
                "Chunks": 0,
            },
        )
        if m.get("sram_words"):
            item["Macro"] = f"{m['sram_words']} × 8"
        item["Chunks"] += 1
    return pd.DataFrame(files.values()), len(rows)


@st.cache_resource
def engine():
    from rag_graph import LibertyRAGGraph

    return LibertyRAGGraph()


def stretch(fn, *args, **kwargs):
    """Works on old and new Streamlit versions (width='stretch' vs use_container_width)."""
    try:
        return fn(*args, width="stretch", **kwargs)
    except Exception:
        return fn(*args, use_container_width=True, **kwargs)


files, chunks = inventory()
macro_count = files["Macro"].replace("", pd.NA).nunique()

if "history" not in st.session_state:
    st.session_state.history = []
if "pending" not in st.session_state:
    st.session_state.pending = None

# ---------------------------------------------------------------------------
# 4. SIDEBAR
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="mark">◈</div><div><b>Liberty Intelligence</b>'
        "<small>GF180MCU · SRAM</small></div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="side-stats"><div><b>{len(files)}</b><span>Liberty files</span></div>'
        f"<div><b>{chunks}</b><span>Data chunks</span></div>"
        f"<div><b>{macro_count}</b><span>SRAM macros</span></div>"
        f"<div><b>{len(files[['Corner','Temperature (°C)','Voltage (V)']].drop_duplicates())}</b>"
        "<span>Conditions</span></div></div>",
        unsafe_allow_html=True,
    )
    st.write("")
    if stretch(st.button, "＋  New conversation"):
        st.session_state.history = []
        st.session_state.pending = None
        st.rerun()
    with st.expander("Characterised conditions"):
        stretch(
            st.dataframe,
            files[["Corner", "Temperature (°C)", "Voltage (V)"]]
            .drop_duplicates()
            .sort_values(["Corner", "Temperature (°C)", "Voltage (V)"]),
            hide_index=True,
        )
    with st.expander("Source files"):
        for macro, group in files.groupby("Macro"):
            st.markdown(f'**{macro or "Unclassified"} SRAM** · {len(group)} files')
            stretch(st.dataframe, group.drop(columns="Macro"), hide_index=True)

# ---------------------------------------------------------------------------
# 5. HELPERS FOR SHOWING AN ANSWER
# ---------------------------------------------------------------------------


def chip(text, kind=""):
    return f'<span class="chip {kind}">{html.escape(str(text))}</span>'


def record_chips(m):
    cell = str(m.get("cell", "")).split("__")[-1]
    out = []
    if cell:
        out.append(chip(cell, "mg"))
    if m.get("pin"):
        out.append(chip(f"pin {m['pin']}", "cy"))
    kind = m.get("timing_type") or m.get("power_mode")
    if kind:
        out.append(chip(kind))
    if m.get("process_corner"):
        out.append(chip(f"{m['process_corner']} · {m.get('temperature_c')}°C · {m.get('voltage_v')} V", "gr"))
    return "".join(out)


def all_results(retrieval):
    return [r for group in retrieval.get("groups", []) for r in group["results"]]


def render(result):
    st.markdown(result["answer"])
    if result.get("status") != "success":
        return
    retrieval = result.get("retrieval") or {}
    records = all_results(retrieval)
    n_tables = sum(len(r["data"].get("tables", {})) for r in records)
    n_sources = len(result.get("sources", []))
    st.markdown(
        '<div class="chips">'
        + chip(f"{len(records)} evidence records", "mg")
        + chip(f"{n_tables} numerical tables", "cy")
        + chip(f"{n_sources} sources")
        + "</div>",
        unsafe_allow_html=True,
    )
    ev_tab, data_tab, src_tab, dbg_tab = st.tabs(["Evidence", "Numerical tables", "Sources", "Query inspector"])

    with ev_tab:
        for r in records:
            st.markdown(
                f'<div class="evi"><div class="chips">{record_chips(r["metadata"])}</div>'
                f'<div class="evi-text">{html.escape(r["text"])}</div></div>',
                unsafe_allow_html=True,
            )

    with data_tab:
        found = False
        for r in records:
            m = r["metadata"]
            for name, t in r["data"].get("tables", {}).items():
                found = True
                title = f"{m.get('sram_words', '')} × 8 · {m.get('pin', '')} · {m.get('timing_type', m.get('power_mode', ''))} · {name}"
                with st.expander(title):
                    st.markdown(f'<div class="chips">{record_chips(m)}</div>', unsafe_allow_html=True)
                    st.caption(f"Source file: {m.get('source_file')}")
                    var = t.get("variables", {}) or {}
                    v1, v2 = var.get("variable_1"), var.get("variable_2")
                    if v1 and v2:
                        st.caption(f"Rows: {v1}  ·  Columns: {v2}")
                    elif v1:
                        st.caption(f"Columns: {v1}")
                    values = t.get("values", [])
                    if values:
                        df = pd.DataFrame(values)
                        x = t.get("index_1") or []
                        y = t.get("index_2") or []
                        if len(x) == len(df):
                            df.index = x
                        if len(y) == len(df.columns):
                            df.columns = y
                        elif len(df) == 1 and len(x) == len(df.columns):
                            df.columns = x
                        df.index = [f"{v:.10g}" for v in df.index]
                        df.columns = [f"{v:.10g}" for v in df.columns]
                        stretch(st.dataframe, df.style.format("{:.10g}"))
                        nums = [v for row in values for v in row]
                        st.markdown(
                            f'<div class="chips">{chip(f"min {min(nums):g}", "cy")}{chip(f"max {max(nums):g}", "mg")}'
                            f'{chip("source units", "gr")}</div>',
                            unsafe_allow_html=True,
                        )
        if not found:
            st.info("No numerical lookup tables in these retrieved records.")

    with src_tab:
        for s in result.get("sources", []):
            st.code(f"[{s['source_id']}] {s['source_file']}", language=None)

    with dbg_tab:
        st.json(result.get("parsed_query", {}))


def message(role, body_fn):
    with st.chat_message(role):
        st.markdown(f'<div class="who">{"You" if role == "user" else "Liberty Assistant"}</div>', unsafe_allow_html=True)
        body_fn()


# ---------------------------------------------------------------------------
# 6. PAGE
# ---------------------------------------------------------------------------

question = st.chat_input("Ask about SRAM timing, power, memory organisation or pins…")
if not question and st.session_state.pending:
    question = st.session_state.pending
st.session_state.pending = None

if not st.session_state.history and not question:
    def _fmt(col):
        vals = sorted({v for v in files[col].dropna().tolist() if v != ""})
        return ", ".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in vals)

    macros_txt = ", ".join(sorted({str(m) for m in files["Macro"].tolist() if m}))
    conds = len(files[["Corner", "Temperature (°C)", "Voltage (V)"]].drop_duplicates())
    st.markdown(
        '<div class="hero"><div class="orb"></div>'
        '<span class="eyebrow">GF180MCU · SRAM · Liberty</span>'
        "<h1>Liberty Intelligence</h1>"
        f"<p>Ask about <b>{len(files)} Liberty (.lib) files</b> for GF180MCU SRAM macros ({macros_txt}). "
        f"Each file is one operating condition ({conds} in total) with corner: {_fmt('Corner')}; "
        f"temperature: {_fmt('Temperature (°C)')} °C; voltage: {_fmt('Voltage (V)')} V. "
        "They hold timing, power, area and pin data.</p>"
        "</div>"
        '<div class="how">'
        '<div><i>1</i><b>Ask in plain English</b><span>Name the macro, pin and quantity, e.g. setup time of CEN in 64x8.</span></div>'
        '<div><i>2</i><b>Give the conditions</b><span>For timing and power numbers, add corner, temperature and voltage, or I will ask.</span></div>'
        '<div><i>3</i><b>Check the sources</b><span>Exact values come from the tables; open the tabs under each answer to verify.</span></div>'
        "</div>"
        '<div class="try">Try asking</div>',
        unsafe_allow_html=True,
    )
    examples = [
        "What is the setup time of CEN in the 64x8 SRAM at TT, 25 C and 1.8 V?",
        "What is the area of the 128x8 SRAM?",
        "Show the rise constraint table for CEN in 256x8 SRAM at FF, 125 C and 1.98 V.",
        "Compare the leakage power of 64x8 and 512x8 SRAM.",
    ]
    cols = st.columns(2)
    for i, text in enumerate(examples):
        with cols[i % 2]:
            st.markdown('<div class="prompt">', unsafe_allow_html=True)
            if stretch(st.button, text, key=f"ex{i}"):
                st.session_state.pending = text
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="topbar"><h2>Liberty Intelligence</h2>'
        "<span>Ask about SRAM timing, power, memory organisation or pins</span></div>",
        unsafe_allow_html=True,
    )

for item in st.session_state.history:
    message("user", lambda q=item["question"]: st.write(q))
    message("assistant", lambda r=item["result"]: render(r))

if question:
    message("user", lambda: st.write(question))
    with st.chat_message("assistant"):
        st.markdown('<div class="who">Liberty Assistant</div>', unsafe_allow_html=True)
        loading = st.empty()
        with loading.container():
            components.html(LOADER, height=100)
        try:
            result = engine().ask(question)
        except Exception:
            result = {"status": "error", "answer": "Unable to process the question. Check the terminal for details."}
            traceback.print_exc()
        finally:
            loading.empty()
    st.session_state.history.append({"question": question, "result": result})
    st.rerun()
