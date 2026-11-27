# Project Documentation — Audit, Data Dictionary, Testing & Viva Reference

- **Course:** Programming for Artificial Intelligence (Fall 2026) — CUSIT
- **Submission Mode:** Solo project (approved by Course Coordinator Syed Muhammad Mohuddin)
- **AI Assistance Disclosure:** AI assistance was used in accordance with course permissions for code structuring, debugging path/environment issues, and drafting report/slide templates; all dataset runs, plots, metrics, and code executions were verified on the actual local datasets.

---

## 1. Repository Structure & Setup Instructions
```text
student-support-AI/
├── data/
│   └── raw/
│       ├── student-mat.csv          # UCI Math dataset (395 rows, ';' separated)
│       └── student-por.csv          # UCI Portuguese dataset (649 rows, ';' separated)
├── docs/
│   ├── project_proposal.md          # Milestone 1 proposal & 5 credible sources
│   └── project_documentation.md     # Audit, data dictionary, error log, contribution & viva guide
├── notebooks/
│   └── student_early_risk.ipynb     # Interactive exploratory and modeling notebook
├── reports/
│   ├── technical_report.pdf         # 8-page formal technical report
│   └── figures/                     # Generated EDA plots and confusion matrices
├── slides/
│   └── presentation_slides.pdf      # 10-slide presentation deck for defence
├── src/
│   ├── student_ai.py                # Initial helper functions
│   └── student_risk_pipeline.py     # Complete modular pipeline & edge-case tests
├── requirements.txt
└── README.md
```

### Quick Reproduction Steps
1. Activate the virtual environment (`venv\Scripts\activate` on Windows).
2. Install dependencies: `pip install pandas numpy matplotlib scikit-learn pytest`.
3. Run the complete pipeline and edge-case test suite:
   ```bash
   python src/student_risk_pipeline.py
   ```

---

## 2. Dataset Search, Audit & Comparison (Milestone 2)
- **Source & Citation:** UCI Machine Learning Repository — *Student Performance Data Set* (Paulo Cortez, University of Minho, Portugal).
- **License & Access:** Creative Commons Attribution 4.0 International (CC BY 4.0); accessed and downloaded locally in November 2026.
- **Two-Dataset Comparison:**

| Audit Dimension | Math Dataset (`student-mat.csv`) | Portuguese Dataset (`student-por.csv`) |
| :--- | :--- | :--- |
| **Rows × Columns** | 395 × 34 (33 raw + `at_risk`) | 649 × 34 (33 raw + `at_risk`) |
| **Missing Values** | 0 | 0 |
| **Exact Duplicate Rows** | 0 | 0 |
| **Not At Risk (`at_risk = 0`)** | 265 students (67.1%) | 549 students (84.6%) |
| **At Risk (`at_risk = 1`)** | 130 students (32.9%) | 100 students (15.4%) |
| **Selection Decision** | Selected as primary benchmark due to higher failure rate (32.9%) and balanced evaluation signal. | Retained as secondary comparison dataset showing stronger class imbalance (15.4% at risk). |

---

## 3. Complete Data Dictionary (33 Raw Features + 1 Derived Target)
| Feature | Type | Description & Range |
| :--- | :--- | :--- |
| `school` | Categorical | Student's school (`GP` = Gabriel Pereira, `MS` = Mousinho da Silveira) |
| `sex` | Categorical | Student's sex (`F` = female, `M` = male) |
| `age` | Numeric | Student's age in years (15 to 22) |
| `address` | Categorical | Home address type (`U` = urban, `R` = rural) |
| `famsize` | Categorical | Family size (`LE3` = ≤ 3, `GT3` = > 3) |
| `Pstatus` | Categorical | Parent's cohabitation status (`T` = living together, `A` = apart) |
| `Medu` / `Fedu` | Ordinal | Mother's / Father's education (0 = none to 4 = higher education) |
| `Mjob` / `Fjob` | Categorical | Mother's / Father's job (`teacher`, `health`, `services`, `at_home`, `other`) |
| `reason` | Categorical | Reason to choose this school (`home`, `reputation`, `course`, `other`) |
| `guardian` | Categorical | Student's guardian (`mother`, `father`, `other`) |
| `traveltime` | Ordinal | Home to school travel time (1 = <15 min to 4 = >1 hour) |
| `studytime` | Ordinal | Weekly study time (1 = <2 hours to 4 = >10 hours) |
| `failures` | Numeric | Number of past class failures (0, 1, 2, or 3 for ≥3) |
| `schoolsup` | Binary | Extra educational school support (`yes` or `no`) |
| `famsup` | Binary | Family educational support (`yes` or `no`) |
| `paid` | Binary | Extra paid classes within the course subject (`yes` or `no`) |
| `activities` | Binary | Extra-curricular activities (`yes` or `no`) |
| `nursery` | Binary | Attended nursery school (`yes` or `no`) |
| `higher` | Binary | Wants to take higher education (`yes` or `no`) |
| `internet` | Binary | Internet access at home (`yes` or `no`) |
| `romantic` | Binary | With a romantic relationship (`yes` or `no`) |
| `famrel` | Ordinal | Quality of family relationships (1 = very bad to 5 = excellent) |
| `freetime` | Ordinal | Free time after school (1 = very low to 5 = very high) |
| `goout` | Ordinal | Going out with friends (1 = very low to 5 = very high) |
| `Dalc` / `Walc` | Ordinal | Workday / Weekend alcohol consumption (1 = very low to 5 = very high) |
| `health` | Ordinal | Current health status (1 = very bad to 5 = very good) |
| `absences` | Numeric | Number of school absences (0 to 93) |
| `G1` / `G2` | Numeric | First period / Second period grade (0 to 20 scale) |
| `G3` | Numeric | Final year grade (0 to 20 scale; used to derive target, excluded from inputs) |
| `at_risk` | Target (0/1) | Derived binary label: `1` if `G3 < 10` (at risk), `0` if `G3 >= 10` (not at risk) |

---

## 4. Error & Edge-Case Log (Milestone 7)
1. **Path Resolution Bug (`FileNotFoundError`):**
   - *Cause:* Jupyter Notebook ran with working directory `notebooks/`, while raw CSVs were still inside `Downloads/student+performance/student/`.
   - *Fix:* Copied `student-mat.csv` and `student-por.csv` into `data/raw/` and used `Path(__file__).resolve().parent.parent` in Python scripts so paths work regardless of launch directory.
2. **CSV Delimiter Check (`sep=";"`):**
   - *Cause:* UCI student files use semicolons (`;`) rather than commas.
   - *Fix:* Enforced `sep=";"` and added an explicit `KeyError` check for `G3` in `load_student_dataset()`.
3. **Automated Edge Cases Verified in `run_edge_case_tests()`:**
   - Missing file path raises descriptive `FileNotFoundError`.
   - Invalid `pass_mark` outside `[0, 20]` raises `ValueError`.
   - Injected `NaN` values in numeric (`absences`) and categorical (`Mjob`) columns are imputed without crashing.
   - Unseen categorical labels during inference are safely ignored via `OneHotEncoder(handle_unknown="ignore")`.

---

## 5. Solo Contribution Matrix & Project Log
- **Solo Student Responsibilities (Coordinator Approved):** Executed all project phases independently—problem framing, literature review, dataset audit, Jupyter EDA, preprocessing pipeline, 3 ML experiments, edge-case testing, technical report, and presentation slides.
- **Milestone Timeline Log:**
  - *Stage 1:* Defined advisor problem, target (`G3 < 10`), and 5 literature sources.
  - *Stage 2:* Audited Math (395×34) and Portuguese (649×34) datasets; verified zero missing/duplicate rows.
  - *Stage 3:* Built modular preprocessing and 4 EDA visualizations.
  - *Stage 4:* Evaluated Logistic Regression baseline and Random Forest models across 3 experiments.
  - *Stage 5:* Added edge-case tests, finalized documentation, 8-page technical report, and 10-slide presentation.

---

## 6. Quick Viva Q&A Cheat Sheet (For Your Defence)
1. **Why did you define `at_risk` as `G3 < 10`?**
   - On the 0–20 Portuguese secondary grading scale, 10 is the minimum passing mark. Students scoring below 10 fail the course and need timely academic support.
2. **Why did you exclude `G3` from the input features?**
   - Including `G3` would be direct target leakage because `at_risk` is computed directly from `G3`.
3. **Why did you run Experiment 3 without `G1` and `G2`?**
   - `G1` and `G2` are mid-term period grades. At the very beginning of the semester, an advisor does not have `G1` or `G2` yet. Testing both setups shows the realistic difference between start-of-term screening (`0.462` recall) and mid-term screening (`0.846–0.885` recall).
4. **Which metric matters most to a school advisor and why?**
   - **Recall on `at_risk = 1`** (alongside F1-score). A false negative means a struggling student gets missed and receives no help, whereas a false positive simply means an advisor holds a supportive check-in conversation.
5. **How did you prevent data leakage during preprocessing?**
   - By splitting the data first using `train_test_split(..., stratify=y)` and placing `SimpleImputer`, `StandardScaler`, and `OneHotEncoder` inside a scikit-learn `Pipeline` fitted strictly on `X_train`.