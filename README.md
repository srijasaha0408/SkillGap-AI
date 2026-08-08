# 🎓 SkillGap AI

### AI-Powered Career & Skill Gap Analyzer

SkillGap AI is an intelligent career guidance platform that analyzes a student's academic profile, technical skills, experience, and communication abilities to provide personalized career insights.

The application combines **Machine Learning** and **Natural Language Processing (NLP)** to predict placement readiness, identify suitable career paths, detect skill gaps, and generate personalized learning recommendations.

---

## 🚀 Features

- 📊 Placement readiness prediction
- 🎯 Career role matching
- 🔍 Personalized skill-gap analysis
- 💡 AI-powered learning recommendations
- 📚 Skill-specific learning guidance
- 🛠️ Project recommendations
- 📅 Personalized weekly learning plan
- 📈 Career compatibility scores
- 🌙 Professional dark-mode interface
- 🧭 Interactive Streamlit dashboard

---

## 🧠 Machine Learning

The application uses a trained Machine Learning model to analyze student profiles and estimate placement readiness.

The model considers factors such as:

- CGPA
- Number of projects
- Internships
- DSA proficiency
- Communication skills
- Certifications
- Python
- SQL
- Git
- Academic performance
- Technical score
- Experience score

The preprocessing pipeline includes:

- Duplicate removal
- Feature engineering
- Outlier handling
- Label encoding
- Feature scaling

---

## 📝 Natural Language Processing

NLP is used to analyze the relationship between a student's skills and different career roles.

The system:

1. Collects the user's technical skills
2. Compares them with career-role requirements
3. Calculates role compatibility
4. Identifies missing skills
5. Generates personalized recommendations

---

## 🎯 Career Analysis

The system provides compatibility scores for multiple career paths.

Example:

| Career Role | Compatibility |
|---|---:|
| Frontend Developer | 86% |
| Backend Developer | 79% |
| Data Analyst | 72% |

The highest-compatible role is highlighted as the user's recommended career direction.

---

## 🔍 Skill Gap Analysis

The application separates skills into:

### ✅ Existing Skills

Skills the user already possesses.

### 📌 Skills to Develop

Skills required for the recommended career path that the user currently lacks.

---

## 💡 Personalized Recommendations

The recommendation engine categorizes missing skills into:

- 🔴 High Priority
- 🟡 Medium Priority
- 🔵 Low Priority

For each skill, the application provides:

- What to focus on
- What to learn
- What to practice
- Project suggestions

---

## 📅 Career Action Plan

The system also generates a structured learning strategy containing:

- Immediate focus areas
- Learning priorities
- Practical project guidance
- DSA preparation
- SQL practice
- Interview preparation
- Weekly learning plan

---

## 🖥️ Application Pages

### 🏠 Dashboard

Provides a concise overview of:

- Placement readiness
- Best career match
- Compatibility
- Top career paths
- Major skill gaps
- Immediate focus areas

### 🎯 Career Analysis

Displays detailed compatibility scores for different career paths.

### 🔍 Skill Gap

Shows:

- Current strengths
- Missing skills
- Skill counts

### 💡 Recommendations

Provides the complete personalized career action plan.

---

## 🛠️ Tech Stack

### Programming

- Python

### Machine Learning

- Scikit-learn
- Random Forest
- StandardScaler
- LabelEncoder

### NLP

- Python-based NLP processing
- Skill matching
- Cosine similarity

### Data Processing

- Pandas
- NumPy

### Model Serialization

- Joblib

### Frontend

- Streamlit
- Custom CSS
- Dark-mode UI

---

## 📁 Project Structure

```text
SkillGap-AI/
│
├── app/
│   └── app.py
│
├── src/
│   ├── nlp_utils.py
│   ├── preprocessing.py
│   ├── train_model.py
│   └── other project modules
│
├── data/
│   ├── student_data.csv
│   └── student_data_clean.csv
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   └── encoders.pkl
│
├── requirements.txt
├── README.md
└── .gitignore