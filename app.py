"""Student Support AI - Streamlit dashboard.

Programming for Artificial Intelligence, CUSIT Peshawar.
Author: Sudais Kamran

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""
from pathlib import Path
import sys

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from student_support_ai import (  # noqa: E402
    PASS_MARK,
    RANDOM_STATE,
    create_risk_target,
    load_student_data,
    run_experiment,
)
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

DATA_PATH = ROOT / "data" / "raw" / "student-mat.csv"
GREEN = "#2b6cb0"
RED = "#c53030"

st.set_page_config(
    page_title="Student Support AI",
    page_icon="🎓",
    layout="wide",
)


# ---------------------------------------------------------------- data + models
@st.cache_data
def load_data() -> pd.DataFrame:
    df = create_risk_target(load_student_data(DATA_PATH))
    df["Group"] = df["at_risk"].map({0: "Passed", 1: "Needed support"})
    return df


@st.cache_resource
def train_models(df: pd.DataFrame):
    base = df.drop(columns=["Group"])
    all_features = [c for c in base.columns if c not in ["G3", "at_risk"]]
    early_features = [c for c in base.columns if c not in ["G1", "G2", "G3", "at_risk"]]
    experiments = [
        (
            "Mid-term check, simple model",
            "Uses everything, including the first two test marks",
            all_features,
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        ),
        (
            "Mid-term check, forest model",
            "Uses everything, including the first two test marks",
            all_features,
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"),
        ),
        (
            "Start-of-term check",
            "No test marks yet, only background and habits",
            early_features,
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, class_weight="balanced"),
        ),
    ]
    results, pipelines = [], {}
    for name, info, cols, clf in experiments:
        metrics, _, _, pipe = run_experiment(base, name, cols, clf)
        metrics["info"] = info
        results.append(metrics)
        pipelines[name] = (pipe, cols)
    return pd.DataFrame(results), pipelines


df = load_data()
results, pipelines = train_models(df)

# ---------------------------------------------------------------- header
st.title("🎓 Student Support AI")
st.markdown(
    "#### Spotting students who may need extra help in Maths, **before** the final exam"
)
st.caption(
    "Programming for Artificial Intelligence · CUSIT Peshawar · Sudais Kamran · "
    "Data: UCI Student Performance (public, anonymous)"
)

with st.sidebar:
    st.header("About this dashboard")
    st.write(
        "Schools usually find out who is struggling only after the final exam, "
        "when it is too late to help. This project asks a simple question:"
    )
    st.info("Can a computer look at a student's record and warn teachers **early**?")
    st.write(
        f"A student counts as **needing support** if their final Maths mark is "
        f"below {PASS_MARK} out of 20 (the pass mark)."
    )
    st.write("Use the tabs on the right to explore the data, see the results, and try a check yourself.")
    st.caption("The warnings are meant only to offer help, such as tutoring. They are never used to punish anyone.")

tab_data, tab_results, tab_try = st.tabs(
    ["📊 The students", "✅ How well it works", "🧑‍🎓 Check a student"]
)

# ---------------------------------------------------------------- tab 1: data
with tab_data:
    n = len(df)
    n_risk = int(df["at_risk"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Students in the data", f"{n}")
    c2.metric("Passed Maths", f"{n - n_risk}", f"{(n - n_risk) / n:.0%}", delta_color="off")
    c3.metric("Needed support (below pass mark)", f"{n_risk}", f"{n_risk / n:.0%}", delta_color="off")

    color = alt.Scale(domain=["Passed", "Needed support"], range=[GREEN, RED])

    left, right = st.columns(2)
    with left:
        st.subheader("Final Maths marks")
        st.caption(f"Each bar counts students with that mark. The red line is the pass mark ({PASS_MARK}/20).")
        hist = (
            alt.Chart(df)
            .mark_bar()
            .encode(
                x=alt.X("G3:O", title="Final mark (out of 20)"),
                y=alt.Y("count():Q", title="Number of students"),
                color=alt.Color("Group:N", scale=color, legend=alt.Legend(title=None, orient="top")),
            )
        )
        st.altair_chart(hist, width="stretch")

    with right:
        st.subheader("Failed classes before")
        st.caption("Students who failed classes in the past were much more likely to need support again.")
        fail = (
            df.assign(failures=df["failures"].astype(str))
            .groupby(["failures", "Group"]).size().reset_index(name="Students")
        )
        chart = (
            alt.Chart(fail)
            .mark_bar()
            .encode(
                x=alt.X("failures:N", title="Number of past failed classes"),
                y=alt.Y("Students:Q", stack="normalize", title="Share of students", axis=alt.Axis(format="%")),
                color=alt.Color("Group:N", scale=color, legend=alt.Legend(title=None, orient="top")),
                tooltip=["failures", "Group", "Students"],
            )
        )
        st.altair_chart(chart, width="stretch")

    left, right = st.columns(2)
    with left:
        st.subheader("Weekly study time")
        st.caption("1 = under 2 hours, 2 = 2 to 5 hours, 3 = 5 to 10 hours, 4 = over 10 hours a week.")
        study = df.groupby("studytime")["at_risk"].mean().reset_index()
        study["Share needing support"] = study["at_risk"]
        chart = (
            alt.Chart(study)
            .mark_bar(color=RED)
            .encode(
                x=alt.X("studytime:O", title="Study time group"),
                y=alt.Y("Share needing support:Q", axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("Share needing support:Q", format=".0%")],
            )
        )
        st.altair_chart(chart, width="stretch")

    with right:
        st.subheader("Average first and second test marks")
        st.caption("Students who later needed support were already behind in the early tests.")
        avg = (
            df.groupby("Group")[["G1", "G2"]].mean().reset_index()
            .melt(id_vars="Group", var_name="Test", value_name="Average mark")
        )
        avg["Test"] = avg["Test"].map({"G1": "1st test", "G2": "2nd test"})
        chart = (
            alt.Chart(avg)
            .mark_bar()
            .encode(
                x=alt.X("Test:N", title=None),
                xOffset="Group:N",
                y=alt.Y("Average mark:Q", title="Average mark (out of 20)"),
                color=alt.Color("Group:N", scale=color, legend=alt.Legend(title=None, orient="top")),
                tooltip=["Group", "Test", alt.Tooltip("Average mark:Q", format=".1f")],
            )
        )
        st.altair_chart(chart, width="stretch")

# ---------------------------------------------------------------- tab 2: results
with tab_results:
    st.markdown(
        "We taught the computer using **316 students** and then tested it on **79 students it had never seen**. "
        "Of those 79, **26 really needed support**. The question is: how many of those 26 did it catch?"
    )

    cols = st.columns(3)
    for col, (_, row) in zip(cols, results.iterrows()):
        caught = int(row["TP"])
        total = int(row["TP"] + row["FN"])
        with col:
            st.subheader(row["experiment"])
            st.caption(row["info"])
            st.metric("Struggling students caught", f"{caught} of {total}")
            st.metric("Right overall", f"{row['accuracy']:.0%}")
            st.metric("Missed students", f"{int(row['FN'])}")
            st.metric("False alarms", f"{int(row['FP'])}")

    st.divider()
    st.subheader("Look closer at one check")
    pick = st.selectbox("Choose a check", results["experiment"].tolist())
    row = results.set_index("experiment").loc[pick]
    grid = pd.DataFrame(
        {
            "Really passed": [int(row["TN"]), int(row["FP"])],
            "Really needed support": [int(row["FN"]), int(row["TP"])],
        },
        index=["Computer said: fine", "Computer said: needs support"],
    )
    st.table(grid)
    st.caption(
        "Top-right box = struggling students the computer missed. Bottom-left box = false alarms. "
        "Missing a struggling student is the bigger problem, so we care most about the top-right box."
    )

    st.success(
        "**What this means:** once the first two tests are marked, the computer catches almost 9 in 10 "
        "students who need help. At the very start of term, with no test marks, it catches far fewer, "
        "so early warnings should only lead to gentle offers of help, checked by a teacher."
    )

# ---------------------------------------------------------------- tab 3: try it
with tab_try:
    st.markdown(
        "Fill in a few details about an imaginary student. Anything not shown here is filled "
        "with the most typical value from the data."
    )
    when = st.radio(
        "When is the check happening?",
        ["After the first two tests (more accurate)", "Start of term, no test marks yet (less accurate)"],
        horizontal=True,
    )
    mid_term = when.startswith("After")

    defaults = {}
    for c in df.columns:
        if c in ["G3", "at_risk", "Group"]:
            continue
        defaults[c] = int(df[c].median()) if pd.api.types.is_numeric_dtype(df[c]) else df[c].mode()[0]

    a, b, c = st.columns(3)
    with a:
        defaults["age"] = st.slider("Age", 15, 22, int(defaults["age"]))
        defaults["sex"] = "F" if st.radio("Sex", ["Female", "Male"], horizontal=True) == "Female" else "M"
        defaults["studytime"] = st.select_slider(
            "Weekly study time", options=[1, 2, 3, 4], value=int(defaults["studytime"]),
            format_func={1: "Under 2 h", 2: "2 to 5 h", 3: "5 to 10 h", 4: "Over 10 h"}.get,
        )
        defaults["failures"] = st.slider("Classes failed before", 0, 3, int(defaults["failures"]))
    with b:
        defaults["absences"] = st.slider("Days absent this year", 0, 75, int(defaults["absences"]))
        defaults["goout"] = st.slider("Going out with friends (1 = rarely, 5 = a lot)", 1, 5, int(defaults["goout"]))
        defaults["health"] = st.slider("Health (1 = poor, 5 = very good)", 1, 5, int(defaults["health"]))
        defaults["higher"] = "yes" if st.toggle("Wants to go to university", value=True) else "no"
    with c:
        defaults["schoolsup"] = "yes" if st.toggle("Gets extra help from school", value=False) else "no"
        defaults["famsup"] = "yes" if st.toggle("Gets study help from family", value=True) else "no"
        defaults["internet"] = "yes" if st.toggle("Has internet at home", value=True) else "no"
        if mid_term:
            defaults["G1"] = st.slider("1st test mark (out of 20)", 0, 20, int(defaults["G1"]))
            defaults["G2"] = st.slider("2nd test mark (out of 20)", 0, 20, int(defaults["G2"]))

    model_name = "Mid-term check, forest model" if mid_term else "Start-of-term check"
    pipe, cols = pipelines[model_name]
    student = pd.DataFrame([{k: defaults[k] for k in cols}])
    prob = float(pipe.predict_proba(student)[0][1])

    st.divider()
    st.metric("Chance this student needs support", f"{prob:.0%}")
    st.progress(prob)
    if prob >= 0.5:
        st.error("⚠️ This student may need support. A good next step is a friendly chat with an advisor or a tutoring offer.")
    else:
        st.success("👍 This student looks on track. Keep an eye on attendance and test marks.")
    st.caption(f"Check used: {model_name}. This is a helper for teachers, not a final decision.")
