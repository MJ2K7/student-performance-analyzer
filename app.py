import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

st.set_page_config(page_title="Student Performance Analyzer", page_icon="📊", layout="wide")
st.title("Student Performance Analyzer")
st.caption("Academic analytics • Grade insights • Exploratory prediction")
rng = np.random.default_rng(42)
demo = pd.DataFrame({"Student": [f"Student {i+1}" for i in range(60)], "Attendance": rng.integers(55, 101, 60), "StudyHours": rng.integers(1, 9, 60)})
for subject in ["Mathematics", "Physics", "Programming"]:
    demo[subject] = np.clip(20 + demo.Attendance * .45 + demo.StudyHours * 4 + rng.normal(0, 10, 60), 0, 100).round(1)
upload = st.sidebar.file_uploader("Upload CSV", type="csv")
try:
    df = pd.read_csv(upload) if upload else demo
except Exception:
    st.error("Could not read the CSV.")
    st.stop()
if not upload:
    st.info("Showing synthetic demonstration data. Upload an anonymized CSV to analyze your own dataset.")
numeric = df.select_dtypes(include="number").columns.tolist()
subjects = st.sidebar.multiselect("Subject marks (0–100)", numeric, default=[c for c in numeric if c not in ["Attendance", "StudyHours"]])
if not subjects or df.empty:
    st.warning("Select subject columns and provide at least one row.")
    st.stop()
marks = df[subjects].replace([np.inf, -np.inf], np.nan)
if marks.isna().any().any() or ((marks < 0) | (marks > 100)).any().any():
    st.error("Subject marks must be complete numeric values between 0 and 100.")
    st.stop()
df = df.copy()
df["Average"] = marks.mean(axis=1).round(2)
df["Rank"] = df["Average"].rank(method="min", ascending=False).astype(int)
st.sidebar.header("Illustrative grade points")
st.sidebar.caption("Not an official university grading scheme.")
credits = {s: st.sidebar.number_input(f"{s} credits", 1, 10, 3, key=s) for s in subjects}
points = marks.apply(lambda c: np.select([c>=90,c>=80,c>=70,c>=60,c>=50,c>=40],[10,9,8,7,6,5],default=0))
df["Estimated SGPA"] = (sum(points[s]*credits[s] for s in subjects)/sum(credits.values())).round(2)
a,b,c,d = st.columns(4)
a.metric("Students", len(df))
b.metric("Mean score", f"{df.Average.mean():.1f}%")
c.metric("Highest average", f"{df.Average.max():.1f}%")
d.metric("All subjects passed", f"{(marks.ge(40).all(axis=1).mean()*100):.1f}%")
overview, records, model = st.tabs(["Overview", "Results", "Prediction"])
with overview:
    st.subheader("Subject averages")
    st.bar_chart(marks.mean())
    st.subheader("Score distribution")
    st.bar_chart(pd.cut(df.Average, bins=[-1,40,60,80,100], labels=["0–40","41–60","61–80","81–100"]).value_counts().sort_index())
    st.write("Subject with lowest average:", marks.mean().idxmin())
with records:
    st.dataframe(df.sort_values("Rank"), use_container_width=True)
    st.download_button("Export results", df.to_csv(index=False), "results.csv", "text/csv")
with model:
    st.caption("Exploratory estimates only; not for admissions, grading or disciplinary decisions.")
    features = st.multiselect("Predictor columns (exclude marks and identifiers)", [x for x in numeric if x not in subjects], default=[x for x in ["Attendance","StudyHours"] if x in numeric and x not in subjects])
    if features:
        clean = df[features+["Average"]].replace([np.inf,-np.inf],np.nan).dropna()
        if len(clean) >= 20:
            X = clean[features]
            y = clean.Average
            Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,random_state=42)
            reg = Ridge().fit(Xtr,ytr)
            st.metric("Held-out mean absolute error", f"{mean_absolute_error(yte, np.clip(reg.predict(Xte),0,100)):.2f} points")
            vals = {f: st.number_input(f, float(X[f].min()), float(X[f].max()), float(X[f].median())) for f in features}
            st.metric("Estimated average", f"{np.clip(reg.predict(pd.DataFrame([vals]))[0],0,100):.1f}%")
        else:
            st.warning("At least 20 complete records are needed.")
    else:
        st.info("Select relevant predictor columns.")
