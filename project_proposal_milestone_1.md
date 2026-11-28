
# Project Proposal — Early Identification of At-Risk Students

- **Institution:** City University of Science & Information Technology (CUSIT), Faculty of Computing and Numerical Sciences
- **Course:** Programming for Artificial Intelligence (Fall 2026)
- **Course Coordinator:** Syed Muhammad Mohuddin (`smm@cusit.edu.pk`)
- **Submission Mode:** Individual / Solo Submission (Formally approved by Course Coordinator; AI tool assistance permitted and disclosed)

---

## 1. Real-World Problem & Stakeholder Analysis
- **Domain:** Education
- **Primary Stakeholder:** Secondary School Academic Advisor
- **Problem Statement:** Academic advisors often discover that a student is failing only after final term examinations, when opportunities for tutoring, attendance intervention, or study-habit coaching have passed. Advisors need an interpretable, data-driven early-warning tool that flags students at risk of failing (`G3 < 10` on a 0–20 grading scale) so they can prioritize supportive outreach early.
- **Intended Use & Boundaries:**
  - **Intended Use:** Supportive screening to prioritize academic advising, tutoring referrals, and attendance check-ins.
  - **Prohibited Use:** Automated grading, disciplinary action, student tracking/streaming, or high-stakes administrative decisions without human review.

## 2. Target Variable & Proposed Input Features
- **Target Variable (`at_risk`):** Binary classification label derived from final grade `G3`, where `1` indicates at risk (`G3 < 10`) and `0` indicates not at risk (`G3 >= 10`).
- **Proposed Input Features:**
  - **Academic History & Interim Grades:** Past class failures (`failures`), extra educational support (`schoolsup`), family educational support (`famsup`), paid extra classes (`paid`), higher education aspiration (`higher`), and interim period grades (`G1`, `G2`, evaluated both with and without interim scores to measure early-term vs. mid-term predictive power).
  - **Engagement & Behavioral Indicators:** Weekly study time (`studytime`), school absences (`absences`), free time (`freetime`), social outings (`goout`), weekday/weekend alcohol consumption (`Dalc`, `Walc`), and travel time (`traveltime`).
  - **Demographic & Household Context:** School (`school`), sex (`sex`), age (`age`), urban/rural address (`address`), family size (`famsize`), parental cohabitation (`Pstatus`), parental education (`Medu`, `Fedu`), parental occupation (`Mjob`, `Fjob`), and home internet access (`internet`).

## 3. Measurable Success Criteria
1. **At-Risk Detection Recall & F1 Performance:** Achieve at least **0.80 recall** and **0.80 F1-score** on the positive `at_risk = 1` class when interim grades (`G1`, `G2`) are available, ensuring most struggling students are caught before final exams.
2. **Actionable Early-Screening & Transparency:** Quantify the performance gap when predicting *before* interim grades (`G1`, `G2` excluded) and deliver clear confusion-matrix trade-offs so a non-technical advisor understands false alarms versus missed students.

## 4. Literature & Background Sources (5 Credible Sources)
1. **Cortez, P., & Silva, A. (2008).** *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of 5th Future Business Technology Conference (FUBUTEC), pp. 5–12. (Original study introducing the UCI Student Performance datasets and demonstrating the strong predictive influence of past grades and failures).
2. **Baker, R. S., & Inventado, P. S. (2014).** *Educational Data Mining and Learning Analytics.* In Learning Analytics (pp. 61–75). Springer. (Establishes foundational methods and ethical guardrails for early-warning student prediction systems).
3. **Romero, C., & Ventura, S. (2020).** *Educational Data Mining and Learning Analytics: An Updated Survey.* WIREs Data Mining and Knowledge Discovery, 10(3), e1355. (Reviews supervised classification algorithms—such as Logistic Regression and Random Forests—for student dropout and failure prediction).
4. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830. (Provides standardized pipelines, preprocessing transformers, and evaluation metrics used to prevent data leakage).
5. **Barocas, S., Hardt, M., & Narayanan, A. (2019).** *Fairness and Machine Learning: Limitations and Opportunities.* MIT Press. (Guides the fairness, bias, and human-in-the-loop safeguards applied to sensitive educational attributes).
