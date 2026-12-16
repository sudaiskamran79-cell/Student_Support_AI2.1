# Student Support AI: Streamlit dashboard

Programming for Artificial Intelligence, CUSIT Peshawar. Author: Sudais Kamran.

The dashboard reuses `src/student_support_ai.py` and the UCI Student Performance (Maths) data in `data/raw/student-mat.csv`. It has three tabs:

1. **The students**: who passed and who needed support, with simple charts.
2. **How well it works**: the three experiments, in plain words (students caught, missed, false alarms).
3. **Check a student**: enter a few details and see the chance that this student needs support.

`scikit-learn==1.8.0` is pinned so the numbers match the README and the notebook (newer versions give slightly different Random Forest results).

## Run on your computer

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Put it online (Streamlit Community Cloud, free)

1. Put this folder's files at the top of a GitHub repository (`app.py`, `requirements.txt`, `src/`, `data/`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app**, pick the repository, branch `main`, main file `app.py`.
4. Under **App URL**, type `student-support-ai-sudais`, then click **Deploy**.
