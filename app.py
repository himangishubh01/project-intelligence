import csv
import html
import io
import re
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import psycopg
import streamlit as st

from chat import answer
from compare import explain, low_chance, project_record
from health import health
from ingest import ingest
from overrun import forecast

st.set_page_config(page_title="Project Intelligence", page_icon="🤖", layout="wide")

GOOD, WARN, BAD, MUTED = "#22c55e", "#f59e0b", "#ef4444", "#94a3b8"
RISK_COLORS = {"low": GOOD, "medium": WARN, "high": BAD}

st.markdown("""
<style>
@keyframes fadeUp {from {opacity: 0; transform: translateY(16px);} to {opacity: 1; transform: translateY(0);}}
@keyframes shimmer {0% {background-position: 0% 50%;} 100% {background-position: 200% 50%;}}
@keyframes glow {0%, 100% {box-shadow: 0 0 0 0 rgba(34,197,94,.5);} 50% {box-shadow: 0 0 0 14px rgba(34,197,94,0);}}
@keyframes floaty {0%, 100% {transform: translateY(0);} 50% {transform: translateY(-10px);}}
@keyframes blink {0%, 45%, 55%, 100% {transform: scaleY(1);} 50% {transform: scaleY(.1);}}
@keyframes talk {0%, 100% {height: 6px;} 50% {height: 13px;}}
@keyframes ping {0%, 100% {opacity: 1;} 50% {opacity: .25;}}
@keyframes waveR {0%, 100% {transform: rotate(0deg);} 50% {transform: rotate(-28deg);}}
@keyframes waveL {0%, 100% {transform: rotate(0deg);} 50% {transform: rotate(28deg);}}

/* ---------- Base surfaces ---------- */
.stApp {background: radial-gradient(circle at 20% 0%, #1e1b4b 0%, #0b1020 55%, #050812 100%);}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stHeader"] *, [data-testid="stToolbar"] *, [data-testid="stAppDeployButton"] * {
    color: #e2e8f0 !important;
}
[data-testid="stSidebar"] {background: #0f1629; border-right: 1px solid rgba(139,92,246,.25);}
[data-testid="stSidebar"] *, .stApp p, .stApp li, [data-testid="stCaptionContainer"] p {color: #e2e8f0 !important;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {color: #f8fafc !important;}

/* ---------- Contrast: dropdowns and text boxes ---------- */
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-baseweb="base-input"],
div[data-testid="stTextInput"] input,
div[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background-color: #1e2740 !important;
    color: #f8fafc !important;
    border: 1px solid #8b5cf6 !important;
    border-radius: 12px !important;
}
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] input,
div[data-testid="stTextInput"] input {
    color: #f8fafc !important;
    -webkit-text-fill-color: #f8fafc !important;
}
input::placeholder {color: #94a3b8 !important; opacity: 1 !important;}
[data-baseweb="select"] svg {fill: #c4b5fd !important;}

/* ---------- Contrast: dropdown menus ---------- */
[data-baseweb="popover"], [data-baseweb="popover"] > div,
[data-baseweb="menu"], ul[role="listbox"] {
    background-color: #1e2740 !important;
    border: 1px solid #8b5cf6 !important;
    border-radius: 12px !important;
}
[data-baseweb="popover"] li, [data-baseweb="menu"] li, li[role="option"] {
    background-color: #1e2740 !important;
    color: #f8fafc !important;
}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {
    background-color: #4c1d95 !important;
    color: #ffffff !important;
}

/* ---------- Contrast: labels, text and captions ---------- */
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label,
.stApp label p {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
    font-size: 0.97rem !important;
}
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {color: #e2e8f0 !important; font-size: 1rem !important;}
[data-testid="stCaptionContainer"] p {color: #cbd5e1 !important;}
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stSidebar"] [data-testid="stRadio"] label div {color: #f1f5f9 !important; font-size: 1rem !important;}

/* ---------- Alerts (info, warning, success, error): dark panels, bright text ---------- */
[data-testid="stAlert"],
[data-testid="stAlertContainer"],
[data-testid="stNotification"],
div[role="alert"] {
    background-color: #1e2740 !important;
    border: 1px solid rgba(139,92,246,.6) !important;
    border-radius: 14px !important;
}
[data-testid="stAlert"] *,
[data-testid="stAlertContainer"] *,
[data-testid="stNotification"] *,
div[role="alert"] * {
    color: #f8fafc !important;
    background-color: transparent !important;
}
[data-testid="stAlert"] svg,
[data-testid="stAlertContainer"] svg,
div[role="alert"] svg {fill: #c4b5fd !important;}

/* ---------- Buttons ---------- */
.stButton > button, .stButton > button:focus {
    background: linear-gradient(90deg, #6366f1, #a855f7) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    padding: 0.55rem 1.4rem !important;
    box-shadow: 0 6px 18px rgba(124,58,237,.35);
    transition: transform .15s, filter .15s;
}
.stButton > button *, .stButton > button:hover * {color: #ffffff !important;}
.stButton > button:hover {filter: brightness(1.12); transform: translateY(-1px);}

/* ---------- Tables and expanders ---------- */
[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden;}
[data-testid="stExpander"] {background: rgba(255,255,255,.04) !important;
                            border: 1px solid rgba(139,92,246,.35) !important; border-radius: 14px !important;}
[data-testid="stExpander"] summary p {color: #f1f5f9 !important; font-weight: 600 !important;}

/* ---------- Hero banner ---------- */
.hero {background: linear-gradient(120deg, #4f46e5, #7c3aed, #db2777, #4f46e5);
       background-size: 300% 300%; animation: shimmer 8s linear infinite;
       padding: 28px 32px; border-radius: 20px; margin-bottom: 18px;
       box-shadow: 0 10px 40px rgba(124,58,237,.35);}
.hero h1 {margin: 0; font-size: 2rem; color: #ffffff !important;}
.hero p {margin: 8px 0 0 0; opacity: .95; color: #ffffff !important; line-height: 1.5;}

/* ---------- KPI cards ---------- */
.kpi-grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 14px; margin: 8px 0 18px 0;}
.kpi {background: rgba(255,255,255,.05); border-radius: 18px; padding: 18px;
      border: 1px solid rgba(139,92,246,.25); box-shadow: 0 0 24px rgba(99,102,241,.12);
      animation: fadeUp .6s ease both; transition: transform .2s, box-shadow .2s, border-color .2s;}
.kpi:hover {transform: translateY(-4px); border-color: #8b5cf6; box-shadow: 0 0 30px rgba(139,92,246,.35);}
.kpi .icon {font-size: 1.5rem;}
.kpi .label {color: #cbd5e1; font-size: .8rem; text-transform: uppercase; letter-spacing: .08em; margin-top: 4px;}
.kpi .value {font-size: 1.9rem; font-weight: 700; color: #ffffff;}

/* ---------- Verdict banners ---------- */
.banner {border-radius: 18px; padding: 18px 22px; color: #052e16; font-size: 1.1rem; font-weight: 700;
         margin: 8px 0 16px 0; background: linear-gradient(90deg, #4ade80, #22c55e);
         animation: fadeUp .6s ease both, glow 2.4s ease-in-out infinite;}
.banner.warn {background: linear-gradient(90deg, #fb923c, #ef4444); color: #ffffff;}

/* ---------- Chat bubbles ---------- */
.bubble-user {background: linear-gradient(90deg, #6366f1, #a855f7); color: #ffffff; padding: 12px 16px;
              border-radius: 18px 18px 4px 18px; margin: 10px 0 6px auto; width: fit-content; max-width: 75%;
              animation: fadeUp .4s ease both;}
.bubble-bot {background: #1e2740; border: 1px solid rgba(139,92,246,.4); color: #f8fafc;
             padding: 12px 16px; border-radius: 18px 18px 18px 4px; margin: 6px 0 10px 0;
             width: fit-content; max-width: 85%; animation: fadeUp .5s ease both;}

/* ---------- Robot ---------- */
.robot-wrap {display: flex; flex-direction: column; align-items: center; margin-top: 60px;
             animation: floaty 3s ease-in-out infinite;}
.speech {background: #1e2740; border: 1px solid #8b5cf6; color: #f8fafc;
         border-radius: 18px; padding: 14px 20px; max-width: 420px; text-align: center; margin-bottom: 18px;
         box-shadow: 0 0 24px rgba(139,92,246,.3); animation: fadeUp .8s ease both; font-size: 1.05rem;}
.robot {position: relative; width: 130px; height: 160px;}
.antenna {position: absolute; top: 0; left: 63px; width: 4px; height: 30px; background: #a78bfa;}
.ping {position: absolute; top: -9px; left: -6px; width: 16px; height: 16px; border-radius: 50%;
       background: #22d3ee; box-shadow: 0 0 14px #22d3ee; animation: ping 1.5s infinite;}
.head {position: absolute; top: 30px; left: 22px; width: 86px; height: 66px;
       background: linear-gradient(145deg, #c4b5fd, #8b5cf6); border-radius: 20px;
       box-shadow: 0 0 28px rgba(139,92,246,.6);}
.eyes {position: absolute; top: 20px; left: 14px; right: 14px; display: flex; justify-content: space-between;}
.eye {width: 16px; height: 16px; background: #0b1020; border-radius: 50%; animation: blink 4s infinite;}
.mouth {position: absolute; bottom: 12px; left: 31px; width: 24px; height: 6px; background: #0b1020;
        border-radius: 4px; animation: talk 1.2s ease-in-out infinite;}
.body {position: absolute; top: 100px; left: 33px; width: 64px; height: 44px;
       background: linear-gradient(145deg, #6366f1, #4338ca); border-radius: 14px;}
.arm {position: absolute; top: 104px; width: 12px; height: 38px; background: #8b5cf6; border-radius: 6px;
      transform-origin: top center;}
.arm.left {left: 14px; animation: waveL 2s ease-in-out infinite;}
.arm.right {right: 14px; animation: waveR 2s ease-in-out infinite;}
</style>
""", unsafe_allow_html=True)


def get_secret(key, default=None):
    """Reads a setting from Streamlit's private secrets (online). Returns the default on your computer."""
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


DB_SETTINGS = {
    "host": get_secret("DB_HOST", "localhost"),
    "port": int(get_secret("DB_PORT", 5432)),
    "dbname": get_secret("DB_NAME", "project_intel"),
    "user": get_secret("DB_USER", "postgres"),
    "sslmode": get_secret("DB_SSLMODE", "prefer"),
}
SAVED_PASSWORD = get_secret("DB_PASSWORD")
UPLOAD_PASSCODE = get_secret("UPLOAD_PASSCODE")

st.sidebar.title("🤖 Project Intelligence")
page = st.sidebar.radio("Go to", ["🏠 Overview", "📤 Upload project", "💬 Ask questions",
                                  "⚖️ Compare X vs Y", "📈 Overrun forecast"])
if SAVED_PASSWORD:
    password = SAVED_PASSWORD
else:
    password = st.sidebar.text_input("PostgreSQL password", type="password")

ROBOT_HTML = """
<div class="robot-wrap">
<div class="speech">Hi! I'm your assistant. Please enter your PostgreSQL password in the sidebar to unlock the dashboard.</div>
<div class="robot">
<div class="antenna"><span class="ping"></span></div>
<div class="head"><div class="eyes"><span class="eye"></span><span class="eye"></span></div><div class="mouth"></div></div>
<div class="body"></div>
<div class="arm left"></div>
<div class="arm right"></div>
</div>
</div>
"""

if not password:
    st.markdown(ROBOT_HTML, unsafe_allow_html=True)
    st.stop()


def connect():
    return psycopg.connect(password=password, **DB_SETTINGS)


try:
    with connect() as con:
        names = [row[0] for row in con.execute("SELECT name FROM projects ORDER BY name")]
except psycopg.OperationalError:
    st.markdown(ROBOT_HTML.replace(
        "Please enter your PostgreSQL password in the sidebar to unlock the dashboard.",
        "I couldn't connect. Check the password and that PostgreSQL is running."),
        unsafe_allow_html=True)
    st.stop()


def clean_summary(text):
    """Turns a Markdown README into a short, plain-text description."""
    plain = re.sub(r"[#*_`>|]+", " ", text or "")
    plain = " ".join(plain.split())
    return plain[:260] + ("…" if len(plain) > 260 else "")


def safe_record(con, name):
    """Returns the project's measurements, or None (with a warning) if it has none."""
    try:
        return project_record(con, name)
    except SystemExit as error:
        st.warning(str(error))
        return None


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1>'
                f'<p>{html.escape(subtitle)}</p></div>', unsafe_allow_html=True)


def kpis(items):
    cards = ""
    for i, (icon, label, value) in enumerate(items):
        cards += (f'<div class="kpi" style="animation-delay:{i * 0.12:.2f}s">'
                  f'<div class="icon">{icon}</div><div class="label">{label}</div>'
                  f'<div class="value">{value}</div></div>')
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def style(fig, height):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#f1f5f9", size=13))
    fig.update_xaxes(tickfont=dict(color="#e2e8f0"), gridcolor="rgba(255,255,255,0.08)",
                     linecolor="rgba(255,255,255,0.15)")
    fig.update_yaxes(tickfont=dict(color="#e2e8f0"), gridcolor="rgba(255,255,255,0.08)",
                     linecolor="rgba(255,255,255,0.15)")
    return fig


def gauge(value, title):
    color = GOOD if value >= 60 else WARN if value >= 40 else BAD
    fig = go.Figure(go.Indicator(
        mode="gauge",
        value=value,
        domain={"x": [0, 1], "y": [0, 1]},
        title={"text": title, "font": {"size": 16, "color": "#f1f5f9"}},
        gauge={"axis": {"range": [0, 100], "tickfont": {"color": "#e2e8f0"}},
               "bar": {"color": color, "thickness": 0.3},
               "bgcolor": "rgba(255,255,255,0.03)",
               "steps": [{"range": [0, 40], "color": "rgba(239,68,68,.25)"},
                         {"range": [40, 60], "color": "rgba(245,158,11,.25)"},
                         {"range": [60, 100], "color": "rgba(34,197,94,.25)"}]}))
    fig.add_annotation(x=0.5, y=0.3, xref="paper", yref="paper", showarrow=False,
                       text=f"<b>{value:.1f}%</b>",
                       font=dict(size=40, color="#ffffff"))
    return style(fig, 300)


def donut(labels, values, title):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.65, sort=False,
                           marker=dict(colors=[GOOD, WARN, MUTED]),
                           textinfo="percent", textfont=dict(color="#ffffff", size=14),
                           hoverinfo="label+value"))
    fig.update_layout(title=dict(text=title, font=dict(color="#f8fafc", size=16)),
                      margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.1, font=dict(color="#e2e8f0")))
    return style(fig, 280)


def timeline_section(info):
    st.subheader("Timeline and cost")
    if info["status_date"] is None:
        st.info("Add a status.csv file with a status_date column to see timeline and cost checks.")
        return
    st.caption(f"As of {info['status_date']:%d %B %Y}")

    planned, actual = info["planned"], info["actual"]
    spend_change = (actual - planned) / planned * 100 if planned else 0.0
    late = sum(1 for m in info["milestones"] if m["flag"] != "On track")
    kpis([("⏰", "Overdue tasks", str(len(info["overdue"]))),
          ("💸", "Spend vs plan", f"{spend_change:+.1f}%"),
          ("🧾", "Spent to date (UAH)", f"{actual:,.0f}"),
          ("🏁", "Milestones at risk or late", str(late))])

    left, right = st.columns(2)
    months = [m["month"] for m in info["months"]]
    fig = go.Figure()
    fig.add_bar(x=months, y=[m["planned"] for m in info["months"]], name="Planned", marker_color=MUTED)
    fig.add_bar(x=months, y=[m["actual"] for m in info["months"]], name="Actual", marker_color="#8b5cf6")
    fig.update_layout(barmode="group", title=dict(text="Monthly spend (UAH)", font=dict(color="#f8fafc")),
                      legend=dict(orientation="h", y=-0.2, font=dict(color="#e2e8f0")))
    left.plotly_chart(style(fig, 320))

    right.markdown("**Milestones**")
    right.dataframe(pd.DataFrame(info["milestones"]), hide_index=True)

    if info["overdue"]:
        st.markdown("**Overdue tasks**")
        st.dataframe(pd.DataFrame(info["overdue"]), hide_index=True)
    else:
        st.success("No overdue tasks as of this date.")


def overview():
    if not names:
        st.info("No projects yet. Use 'Upload project' first.")
        return
    choice = st.selectbox("Choose a project", names)
    with connect() as con:
        pid, summary = con.execute("SELECT id, summary FROM projects WHERE name = %s",
                                   (choice,)).fetchone()
        record = safe_record(con, choice)
        files = dict(con.execute("SELECT file_name, content FROM documents WHERE project_id = %s",
                                 (pid,)).fetchall())
    hero(choice, clean_summary(summary))
    timeline_section(health(files))
    if record is None:
        st.info("This project has no risk measurements, so it can't be scored. "
                "Use Ask questions to search its documents.")
        return

    tasks = list(csv.DictReader(io.StringIO(files.get("tasks.csv", ""))))
    risks = list(csv.DictReader(io.StringIO(files.get("risks.csv", ""))))
    statuses = [t.get("status", "").strip().lower() for t in tasks]
    done = statuses.count("done")
    in_progress = statuses.count("in progress")
    to_do = len(statuses) - done - in_progress
    open_risks = sum(1 for r in risks if r.get("status", "").strip().lower() == "open")

    chances = low_chance(record)[1]
    st.subheader("Risk")
    kpis([("👥", "Team size", f"{record['team_size']:.0f}"),
          ("💰", "Budget (UAH)", f"{record['planned_budget_uah']:,.0f}"),
          ("✅", "Tasks done", f"{done} of {len(tasks)}"),
          ("⚠️", "Open risks", str(open_risks))])

    left, right = st.columns(2)
    left.plotly_chart(gauge(chances["low"] * 100, "Chance of low risk"))
    right.plotly_chart(donut(["Done", "In progress", "To do"], [done, in_progress, to_do],
                             "Task progress"))

    st.subheader("Predicted risk levels")
    levels = ["low", "medium", "high"]
    values = [chances[lvl] * 100 for lvl in levels]
    bars = go.Figure(go.Bar(x=[lvl.title() for lvl in levels], y=values,
                            marker_color=[RISK_COLORS[lvl] for lvl in levels],
                            text=[f"{v:.0f}%" for v in values], textposition="outside",
                            textfont=dict(color="#f8fafc", size=14)))
    bars.update_layout(yaxis=dict(range=[0, 100], title=dict(text="Chance (%)", font=dict(color="#e2e8f0"))),
                       margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(style(bars, 320))
    st.caption("The model is reliable for telling low-risk projects apart. "
               "It cannot yet flag high-risk projects.")

    with st.expander("All measurements"):
        st.dataframe(pd.DataFrame([(k, str(v)) for k, v in record.items()],
                                  columns=["Measurement", "Value"]), hide_index=True)


def upload():
    hero("Upload a project", "Add any project to the system as a .zip file.")
    st.write("Put the project's documents, CSV files and metrics.csv at the top level of the zip, "
             "not inside a folder.")
    if UPLOAD_PASSCODE:
        entered = st.text_input("Upload passcode", type="password", placeholder="Ask the project owner")
        if entered != UPLOAD_PASSCODE:
            st.info("Enter the upload passcode to add a project.")
            return
    name = st.text_input("Project name", placeholder="e.g. My Project")
    file = st.file_uploader("Project zip file", type=["zip"])
    if st.button("Save project", disabled=not (name.strip() and file)):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "project.zip"
            path.write_bytes(file.getvalue())
            try:
                ingest(path, name.strip(), password, **DB_SETTINGS)
                st.success(f"Saved '{name.strip()}'. Open Overview or Ask questions to see it.")
            except SystemExit as error:
                st.error(str(error))
            except Exception as error:
                st.error(f"Could not save the project: {error}")


def ask():
    hero("Ask questions", "Answers come only from the project's own files and data.")
    if not names:
        st.info("No projects yet. Use 'Upload project' first.")
        return
    choice = st.selectbox("Project", names)
    question = st.text_input("Your question", placeholder="e.g. How many open tasks?")
    if st.button("Ask") and question.strip():
        with connect() as con:
            pid = con.execute("SELECT id FROM projects WHERE name = %s", (choice,)).fetchone()[0]
            reply = answer(con, pid, question)
        st.session_state.setdefault("chat", []).append((choice, question, reply))

    for project, q, reply in st.session_state.get("chat", []):
        if project != choice:
            continue
        reply_html = html.escape(reply).replace("\n", "<br>")
        st.markdown(f'<div class="bubble-user">{html.escape(q)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="bubble-bot">{reply_html}</div>', unsafe_allow_html=True)


def compare():
    hero("Compare X vs Y", "Which project is predicted to be less risky, and why?")
    if len(names) < 2:
        st.info("Save at least two projects to compare them.")
        return
    col1, col2 = st.columns(2)
    a = col1.selectbox("Project A", names, index=0)
    b = col2.selectbox("Project B", names, index=1)
    if a == b:
        st.warning("Choose two different projects.")
        return
    if not st.button("Compare", type="primary"):
        return

    with connect() as con:
        ra = safe_record(con, a)
        rb = safe_record(con, b)
    if ra is None or rb is None:
        st.info("Both projects need risk measurements to be compared.")
        return

    chance_a = low_chance(ra)[0]
    chance_b = low_chance(rb)[0]
    g1, g2 = st.columns(2)
    g1.plotly_chart(gauge(chance_a * 100, a))
    g2.plotly_chart(gauge(chance_b * 100, b))

    gap = chance_a - chance_b
    if abs(gap) < 0.02:
        st.info("Too close to call: the difference is under 2 points.")
        return
    if gap > 0:
        win, lose, w, l = a, b, ra, rb
    else:
        win, lose, w, l = b, a, rb, ra
    st.markdown(f'<div class="banner">🏆 {html.escape(win)} is predicted to be better than '
                f'{html.escape(lose)}, by {abs(gap) * 100:.1f} points of low-risk chance.</div>',
                unsafe_allow_html=True)

    reasons = [e for e in explain(w, l) if e[3] > 0][:5]
    if reasons:
        st.subheader("Why")
        labels = [f.replace("_", " ") for f, _, _, _ in reasons]
        points = [effect * 100 for _, _, _, effect in reasons]
        fig = go.Figure(go.Bar(x=points, y=labels, orientation="h", marker_color=GOOD,
                               text=[f"+{p:.1f}" for p in points], textposition="outside",
                               textfont=dict(color="#f8fafc", size=14)))
        fig.update_layout(xaxis=dict(title=dict(text="Points in favour of the winner", font=dict(color="#e2e8f0"))),
                          yaxis=dict(autorange="reversed"),
                          margin=dict(l=10, r=40, t=10, b=10))
        st.plotly_chart(style(fig, 60 + 60 * len(labels)))
        table = pd.DataFrame([{"Measurement": f.replace("_", " "), win: str(wv), lose: str(lv)}
                              for f, lv, wv, _ in reasons])
        st.dataframe(table, hide_index=True)
    st.caption("This result uses the chance of low risk, because the model cannot yet "
               "reliably flag high-risk projects.")


def overrun_page():
    hero("Overrun forecast", "Estimates the chance that a project's budget overruns by more than 30%, "
                             "using its planning inputs only.")
    if not names:
        st.info("No projects yet. Use 'Upload project' first.")
        return
    choice = st.selectbox("Choose a project", names)
    with connect() as con:
        record = safe_record(con, choice)
    if record is None:
        st.info("This project has no planning measurements, so no forecast can be made.")
        return
    try:
        result = forecast(record)
    except FileNotFoundError as error:
        st.error(str(error))
        return

    p_over = result["probability"]
    p_within = (1 - p_over) * 100
    threshold = result["threshold_pct"]
    if p_over >= 0.5:
        st.markdown(f'<div class="banner warn">⚠️ {html.escape(choice)} is likely to overrun its budget '
                    f'by more than {threshold}%.</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="banner">✅ {html.escape(choice)} is likely to stay within its budget '
                    f'overrun of {threshold}%.</div>', unsafe_allow_html=True)

    kpis([("📉", "Chance of overrun", f"{p_over:.0%}"),
          ("🎯", "Model accuracy (CV)", f"{result['cv_accuracy']:.0%}"),
          ("📊", "Baseline accuracy", f"{result['baseline']:.0%}"),
          ("🔬", "Model AUC", f"{result['cv_auc']:.2f}")])

    left, right = st.columns(2)
    left.plotly_chart(gauge(p_within, f"Chance of staying within {threshold}%"))
    right.markdown(
        "**How to read this**\n\n"
        "- The forecast uses planning inputs only, not what has happened so far.\n"
        f"- An AUC of 0.5 is a coin flip. This model scores {result['cv_auc']:.2f}, "
        "so it ranks projects better than chance.\n"
        f"- Its accuracy ({result['cv_accuracy']:.0%}) is only a little above the baseline "
        f"({result['baseline']:.0%}), so treat it as an early warning, not a certainty."
    )

    with st.expander("Planning inputs used for this forecast"):
        st.dataframe(pd.DataFrame([(k.replace("_", " "), str(v)) for k, v in result["inputs"].items()],
                                  columns=["Input", "Value"]), hide_index=True)


if page.endswith("Overview"):
    overview()
elif page.endswith("Upload project"):
    upload()
elif page.endswith("Ask questions"):
    ask()
elif page.endswith("Overrun forecast"):
    overrun_page()
else:
    compare()