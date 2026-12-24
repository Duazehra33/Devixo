# Task 01 – Python Programming, Data Analysis & Visualization
**Devixo Solutions – AI/ML Internship Program**

## Objective
Build a complete data-analysis workflow: load → understand → clean → EDA → statistics → visualize → insights → report.

## Dataset
- **Name:** Titanic Passenger Dataset
- **Source:** Kaggle / seaborn built-in
- **Size:** 891 records × 11 columns
- **Features:** survived, pclass, sex, age, sibsp, parch, fare, embarked, class, who, deck, embark_town, alive, alone

## Technologies & Libraries
- Python 3.x, Pandas, NumPy, Matplotlib, Seaborn, Streamlit (bonus)

## Project Workflow
Dataset Selection → Loading → Understanding → Cleaning → EDA → Statistical Analysis → Visualization → Insights → Conclusion → Documentation → GitHub

## Major Findings
- Overall survival rate ≈ 38.4%
- Females ≈ 74% vs Males ≈ 18.9% survival
- 1st class avg fare much higher than 3rd class
- Fare heavily right-skewed with outliers
- Age approximately normal (mean ≈ 29.7)

## How to Run
```bash
pip install pandas numpy matplotlib seaborn streamlit
python main.py                 # full analysis + plots in ./images
streamlit run app/app.py       # interactive dashboard (bonus)