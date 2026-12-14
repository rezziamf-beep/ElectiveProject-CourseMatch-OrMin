import html
import json
import os

import joblib
import pandas as pd
import streamlit as st

from recommender import (RIASEC_KEYS, quiz_items, riasec_scores, build_row, top_k, filter_schools, explain,
                         prepare_schools, top_k_for, OM, OUT, ANYWHERE)

APP_NAME = "CourseMatch OrMin"
MODEL_FILE, SCHOOL_FILE, IMPORTANCE_FILE, INFO_FILE = "course_model.joblib", "schools.csv", "feature_importance.json", "model_info.json"
GROUP_MAP_FILE = "group_map.json"
# If the blue text boxes ever look wrong in your browser, set this to False for a simpler look.
INPUT_STYLE_BLUE = True

NAVY, SLATE, TAN, BEIGE, PAPER = "#12214F", "#3D5080", "#BDB5A3", "#E6E1CC", "#F5F3EE"

st.set_page_config(page_title=APP_NAME, page_icon="🎓", layout="centered")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp, button, input, textarea, select { font-family: 'Poppins', 'Segoe UI', Arial, sans-serif; }
.stApp { background-color: __PAPER__; color: __NAVY__; }
.block-container { padding-top: 1.6rem; max-width: 720px; }
h1, h2, h3, h4 { color: __NAVY__; font-weight: 700; }
.hero { background: __NAVY__; color: #fff; border-radius: 16px; padding: 22px 26px 20px; border-bottom: 8px solid __TAN__; margin-bottom: 14px; }
.hero h1 { color: #fff; font-size: 1.7rem; margin: 0 0 6px 0; padding: 0; }
.hero p { color: #E8EAF2; margin: 0; font-size: 0.85rem; line-height: 1.5; }
.step { color: __SLATE__; font-size: 0.78rem; font-weight: 500; margin: 6px 0 4px 2px; }
.track { background: __TAN__; border-radius: 6px; height: 7px; margin-bottom: 14px; }
.track > div { background: __SLATE__; border-radius: 6px; height: 7px; }
div[data-testid="stForm"], div[data-testid="stVerticalBlockBorderWrapper"] { background: __BEIGE__; border: none; border-radius: 18px; padding: 18px 20px; }
div[data-testid="stForm"] h3 { margin-top: 0; }
/* buttons: navy (primary) and tan (secondary) */
button[data-testid="stBaseButton-primary"], button[data-testid="stBaseButton-primaryFormSubmit"], button[data-testid="stBaseButton-secondaryFormSubmit"],
button[kind="primary"], button[kind="primaryFormSubmit"], button[kind="secondaryFormSubmit"] {
  background: __NAVY__ !important; color: #fff !important; border: none !important; border-bottom: 4px solid __TAN__ !important; border-radius: 10px !important; font-weight: 600 !important; }
button[data-testid="stBaseButton-secondary"], button[kind="secondary"] {
  background: __TAN__ !important; color: __NAVY__ !important; border: none !important; border-radius: 10px !important; font-weight: 600 !important; }
button[data-testid="stBaseButton-primary"] p, button[data-testid="stBaseButton-primaryFormSubmit"] p, button[data-testid="stBaseButton-secondaryFormSubmit"] p { color: #fff !important; }
/* results */
.rec { background: __PAPER__; border-left: 7px solid __NAVY__; border-radius: 10px; padding: 11px 16px 12px; margin-bottom: 9px; }
.rec .name { font-weight: 700; font-size: 0.92rem; color: __NAVY__; }
.rec .pct { float: right; font-weight: 700; font-size: 0.9rem; color: __SLATE__; }
.rec .bar { background: __TAN__; border-radius: 6px; height: 7px; margin-top: 8px; }
.rec .bar > div { background: __NAVY__; border-radius: 6px; height: 7px; }
.small { font-size: 0.74rem; color: __SLATE__; }
.tablewrap { overflow-x: auto; margin: 6px 0 10px; }
.tbl { width: 100%; border-collapse: collapse; font-size: 0.74rem; background: __PAPER__; border-radius: 8px; overflow: hidden; }
.tbl th { background: __NAVY__; color: #fff; text-align: left; padding: 8px 10px; font-weight: 600; white-space: nowrap; }
.tbl td { padding: 8px 10px; border-bottom: 1px solid __TAN__; color: __NAVY__; vertical-align: top; }
.tbl a { color: __SLATE__; font-weight: 600; }
.note { background: __SLATE__; color: #fff; border-radius: 10px; padding: 14px 18px; font-size: 0.8rem; line-height: 1.55; margin: 12px 0; }
div[data-testid="stExpander"] { background: __PAPER__; border: 1px solid __TAN__; border-radius: 10px; }
button[data-baseweb="tab"] { font-weight: 600; }
__INPUTS__
</style>
"""
INPUT_CSS = """
div[data-baseweb="select"], div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="input"] > div { background-color: __SLATE__ !important; border-radius: 10px !important; }
div[data-baseweb="select"] *, div[data-baseweb="input"] *, div[data-testid="stNumberInput"] button { color: #fff !important; -webkit-text-fill-color: #fff !important; }
div[data-baseweb="select"] svg, div[data-testid="stNumberInput"] svg { fill: #fff !important; }
"""
css = CSS.replace("__INPUTS__", INPUT_CSS if INPUT_STYLE_BLUE else "")
for k, v in {"__NAVY__": NAVY, "__SLATE__": SLATE, "__TAN__": TAN, "__BEIGE__": BEIGE, "__PAPER__": PAPER}.items():
    css = css.replace(k, v)
st.markdown(css, unsafe_allow_html=True)

st.markdown(f"<div class='hero'><h1>{APP_NAME}</h1><p>Find college program groups that fit you, and schools in "
            "Oriental Mindoro that offer them</p></div>", unsafe_allow_html=True)

# ---------- Load files ----------
if not (os.path.exists(MODEL_FILE) and os.path.exists(SCHOOL_FILE)):
    st.error("Missing files. Run `python train.py` first, and make sure `schools.csv` is in this folder.")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


@st.cache_data
def load_schools():
    gmap = json.load(open(GROUP_MAP_FILE, encoding="utf-8")) if os.path.exists(GROUP_MAP_FILE) else {}
    return prepare_schools(pd.read_csv(SCHOOL_FILE), gmap)    # school rows relabeled with the model's program groups


model, schools = load_model(), load_schools()
K = top_k_for(len(model.classes_))

_info = {}
if os.path.exists(INFO_FILE):
    with open(INFO_FILE) as f:
        _info = json.load(f)
    if _info.get("pilot"):
        st.warning(f"Pilot version: the model is trained on only {_info['records']} survey responses, and some program groups "
                   "have very few examples. Recommendations are for demonstration only.")
    else:
        st.markdown(f"<div class='small'>Proof of concept: the model learned from {_info['records']} survey responses "
                    "from college students in Oriental Mindoro.</div>", unsafe_allow_html=True)

SHORT = {"Technology, Computing and Engineering": "Technology & Engineering",
         "Health, Agriculture and Natural Sciences": "Health & Agriculture",
         "Education, Social Sciences, Criminology and Arts": "Education & Social Sciences",
         "Information Technology and Computing": "IT & Computing", "Engineering, Architecture and Industrial Technology": "Engineering",
         "Business, Accountancy, Hospitality and Tourism": "Business", "Education and Teacher Training": "Education",
         "Health Sciences": "Health", "Social Sciences, Communication, Criminology and Arts": "Social Sciences",
         "Agriculture, Fisheries and Natural Sciences": "Agriculture"}


def html_table(df, columns, headers):
    """Small HTML table with a navy header (links are clickable)."""
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in columns:
            v = "" if pd.isna(r[c]) else str(r[c])
            if c == "website" and v.startswith("http"):
                cells.append(f"<td><a href='{html.escape(v)}' target='_blank' rel='noopener'>Visit</a></td>")
            else:
                cells.append(f"<td>{html.escape(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    head = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    return f"<div class='tablewrap'><table class='tbl'><tr>{head}</tr>{''.join(rows)}</table></div>"


# ---------- Step handling ----------
ss = st.session_state
ss.setdefault("step", 1)
STEPS = ["Profile", "Interests", "Preferences", "Results"]


def go(n):
    ss["step"] = n
    st.rerun()


st.markdown(f"<div class='step'>Step {ss['step']} of 4: {STEPS[ss['step'] - 1]}</div>"
            f"<div class='track'><div style='width:{ss['step'] * 25}%'></div></div>", unsafe_allow_html=True)

# ---------- Step 1: profile ----------
if ss["step"] == 1:
    p = ss.get("profile", {})
    strands = ["STEM", "ABM", "HUMSS", "GAS", "TVL", "Other"]
    with st.form("profile_form"):
        st.subheader("Your senior high school record")
        strand = st.selectbox("Strand", strands, index=strands.index(p.get("strand", "STEM")))
        gwa = st.number_input("General weighted average (60 to 100)", 60.0, 100.0, float(p.get("gwa", 85.0)), 0.1)
        math = st.number_input("Math grade (60 to 100)", 60.0, 100.0, float(p.get("math", 85.0)), 0.1)
        sci = st.number_input("Science grade (60 to 100)", 60.0, 100.0, float(p.get("sci", 85.0)), 0.1)
        eng = st.number_input("English grade (60 to 100)", 60.0, 100.0, float(p.get("eng", 85.0)), 0.1)
        if st.form_submit_button("Next: interest quiz ›", type="primary", use_container_width=True):
            ss["profile"] = dict(strand=strand, gwa=gwa, math=math, sci=sci, eng=eng)
            go(2)

# ---------- Step 2: interest quiz ----------
elif ss["step"] == 2:
    saved = ss.get("quiz", {})
    with st.form("quiz_form"):
        st.subheader("Interest quiz")
        st.caption("Rate each statement: 1 = not at all, 5 = very much. There are no right or wrong answers.")
        answers = {}
        for i, (key, text) in enumerate(quiz_items()):
            answers[i] = st.radio(f"{i + 1}. {text}", [1, 2, 3, 4, 5], index=saved.get(i, 3) - 1, horizontal=True, key=f"q{i}")
        if st.form_submit_button("Next: preferences ›", type="primary", use_container_width=True):
            ss["quiz"] = answers
            go(3)
    if st.button("‹ Back"):
        go(1)

# ---------- Step 3: preferences ----------
elif ss["step"] == 3:
    pref = ss.get("pref", {})
    towns = [ANYWHERE] + sorted(schools.loc[schools["area"] == OM, "city"].dropna().unique())
    types = ["Any", "Public (SUC/LUC)", "Private"]
    with st.form("pref_form"):
        st.subheader("School preferences")
        st.caption("These only filter the school list. They are not used by the prediction model.")
        town = st.selectbox("Town in Oriental Mindoro", towns, index=towns.index(pref["town"]) if pref.get("town") in towns else 0)
        stype = st.radio("School type", types, index=types.index(pref.get("stype", "Any")), horizontal=True)
        tuition = st.slider("Maximum tuition per semester (PHP)", 0, 150000, int(pref.get("tuition", 40000)), 1000)
        outside = st.checkbox("Also show options outside Oriental Mindoro", value=pref.get("outside", True))
        if st.form_submit_button("Get recommendations ›", type="primary", use_container_width=True):
            ss["pref"] = dict(town=town, stype=stype, tuition=tuition, outside=outside)
            go(4)
    if st.button("‹ Back"):
        go(2)

# ---------- Step 4: results ----------
else:
    p, pref, quiz = ss["profile"], ss["pref"], ss["quiz"]
    grouped = {k: [] for k in RIASEC_KEYS}
    for i, (key, _) in enumerate(quiz_items()):
        grouped[key].append(quiz[i])
    scores = riasec_scores(grouped)
    row = build_row(p["strand"], p["gwa"], p["math"], p["sci"], p["eng"], scores)
    results = top_k(model, row, K)

    with st.container(border=True):
        st.subheader(f"Your top {K} program group matches")
        for rank, (group, prob) in enumerate(results, 1):
            st.markdown(f"<div class='rec'><span class='pct'>{prob:.0%}</span><div class='name'>{rank}. {html.escape(group)}</div>"
                        f"<div class='bar'><div style='width:{max(prob * 100, 2):.0f}%'></div></div></div>", unsafe_allow_html=True)
        st.markdown("<div class='small'>Percentages show how strongly the model matches your profile to each program group. "
                    "They are not chances of success or admission.</div>", unsafe_allow_html=True)

        st.subheader("Schools offering these programs")
        tabs = st.tabs([SHORT.get(g, g.split(",")[0]) for g, _ in results])
        for tab, (group, _) in zip(tabs, results):
            with tab:
                st.markdown(f"**{group}**")
                local = filter_schools(schools, group, OM, pref["town"], pref["stype"], pref["tuition"])
                st.markdown(f"<div class='small'>In Oriental Mindoro</div>", unsafe_allow_html=True)
                if local.empty:
                    st.info("No school in the Oriental Mindoro list matches these filters yet. Try 'Anywhere in Oriental Mindoro', "
                            "'Any' school type, or a higher tuition limit" + (", or see the options outside Oriental Mindoro below." if pref["outside"] else "."))
                else:
                    st.markdown(html_table(local, ["school_name", "city", "school_type", "program_name", "tuition_note", "website"],
                                           ["School", "Campus / town", "Type", "Programs", "Tuition / sem", "Website"]), unsafe_allow_html=True)
                if pref["outside"]:
                    away = filter_schools(schools, group, OUT, "", pref["stype"], pref["tuition"])
                    with st.expander(f"Outside Oriental Mindoro ({len(away)} options)", expanded=local.empty and not away.empty):
                        if away.empty:
                            st.write("No outside options match these filters.")
                        else:
                            st.markdown(html_table(away, ["school_name", "city", "region", "school_type", "program_name", "tuition_note", "website"],
                                                   ["School", "City", "Region", "Type", "Programs", "Tuition / sem", "Website"]), unsafe_allow_html=True)
        st.markdown("<div class='small'>Tuition figures are estimates and can change. Free tuition in state and local universities applies "
                    "only to eligible students. Always confirm programs, fees, and requirements with the school.</div>", unsafe_allow_html=True)
        with st.expander("Why these results?"):
            for note in explain(IMPORTANCE_FILE, scores, p["strand"]):
                st.write("• " + note)
            if _info.get("records"):
                st.write(f"• The model learned from {_info['records']} survey responses, so treat the percentages as rough guidance.")
        st.markdown(f"<div class='note'>{APP_NAME} gives suggestions based on patterns in survey data. It does not guarantee admission "
                    "or success. Please talk with your guidance counselor and check each school's requirements.</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        if c1.button("‹ Edit preferences", use_container_width=True):
            go(3)
        if c2.button("Start over", type="primary", use_container_width=True):
            for k in ["profile", "quiz", "pref"] + [f"q{i}" for i in range(18)]:
                ss.pop(k, None)
            go(1)
