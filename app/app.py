import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from nlp_utils import (
    calculate_role_similarity,
    get_skill_gap,
    get_recommendations
)

st.set_page_config(
    page_title="SkillGap AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    html,
    body,
    [data-testid="stApp"],
    [data-testid="stAppViewContainer"] {
        background-color: #080b19 !important;
        color: #f8fafc !important;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(
                circle at 85% 5%,
                rgba(99, 102, 241, 0.08),
                transparent 35%
            ),
            #080b19 !important;
    }

    .block-container {
        max-width: 1450px !important;
        padding-top: 3.5rem !important;
        padding-bottom: 4rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    footer {
        visibility: hidden;
    }

    section[data-testid="stSidebar"] {
        background: #0d1326 !important;
    }

    section[data-testid="stSidebar"] > div {
        background: #0d1326 !important;
    }

    section[data-testid="stSidebar"] hr {
        border-color: #263047 !important;
    }

    section[data-testid="stSidebar"] h1 {
        color: #f8fafc !important;
        font-weight: 800 !important;
    }

    section[data-testid="stSidebar"] h3 {
        color: #cbd5e1 !important;
        font-weight: 700 !important;
    }

    section[data-testid="stSidebar"] p {
        color: #94a3b8 !important;
    }

    section[data-testid="stSidebar"] .stRadio label {
        color: #cbd5e1 !important;
        font-size: 0.95rem !important;
    }

    h1 {
        color: #f8fafc !important;
        font-weight: 850 !important;
        line-height: 1.2 !important;
    }

    h2 {
        color: #f8fafc !important;
        font-weight: 800 !important;
    }

    h3 {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.05rem;
        margin-top: -8px;
        margin-bottom: 24px;
    }

    .stSelectbox label,
    .stMultiSelect label,
    .stNumberInput label,
    .stSlider label {
        color: #e2e8f0 !important;
        font-weight: 650 !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #151b2d !important;
        border: 1px solid #303a52 !important;
        border-radius: 10px !important;
        min-height: 48px !important;
    }

    div[data-baseweb="select"] span {
        color: #f8fafc !important;
    }

    div[data-baseweb="select"] input {
        color: #f8fafc !important;
    }

    div[data-testid="stNumberInput"] {
        background-color: #151b2d !important;
        border-radius: 10px !important;
    }

    div[data-testid="stNumberInput"] > div {
        background-color: #151b2d !important;
        border: 1px solid #303a52 !important;
        border-radius: 10px !important;
    }

    div[data-testid="stNumberInput"] input {
        background-color: #151b2d !important;
        color: #f8fafc !important;
        -webkit-text-fill-color: #f8fafc !important;
        caret-color: #a78bfa !important;
    }

    div[data-testid="stNumberInput"] button {
        background-color: #151b2d !important;
        color: #f8fafc !important;
    }

    div[data-testid="stNumberInput"] button svg {
        fill: #f8fafc !important;
        color: #f8fafc !important;
    }

    div[data-testid="stNumberInput"] button:hover {
        background-color: #20263b !important;
    }

    div[data-testid="stNumberInput"] button:hover svg {
        fill: #a78bfa !important;
    }

    [data-baseweb="tag"] {
        background: #4f46e5 !important;
        border-radius: 20px !important;
    }

    [data-baseweb="tag"] span {
        color: white !important;
    }

    div.stButton > button {
        width: 100%;
        min-height: 54px;
        border-radius: 12px;
        background:
            linear-gradient(
                135deg,
                #4f46e5,
                #7c3aed
            ) !important;
        border: 1px solid #6366f1 !important;
        color: white !important;
        font-weight: 750 !important;
        font-size: 0.96rem !important;
        box-shadow:
            0 10px 30px rgba(79, 70, 229, 0.22);
    }

    div.stButton > button:hover {
        border-color: #a78bfa !important;
        transform: translateY(-1px);
    }

    div.stButton > button:disabled {
        background: #20263b !important;
        border-color: #30384f !important;
        color: #64748b !important;
        box-shadow: none !important;
        transform: none !important;
    }

    [data-testid="stAlert"] {
        border-radius: 10px !important;
    }

    div[data-testid="stMetric"] {
        background:
            linear-gradient(
                135deg,
                #151b2d,
                #101625
            );
        border: 1px solid #29334a;
        border-radius: 14px;
        padding: 18px;
        min-height: 125px;
    }

    div[data-testid="stMetricLabel"] {
        color: #94a3b8 !important;
    }

    div[data-testid="stMetricValue"] {
        color: #f8fafc !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

models_path = BASE_DIR / "models"

model = joblib.load(
    models_path / "best_model.pkl"
)

encoders = joblib.load(
    models_path / "encoders.pkl"
)

scaler = joblib.load(
    models_path / "scaler.pkl"
)

with st.sidebar:

    st.title("🎓 SkillGap AI")

    st.caption(
        "Your intelligent career companion"
    )

    st.divider()

    st.subheader("Navigation")

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🎯 Career Analysis",
            "🔍 Skill Gap",
            "💡 Recommendations"
        ],
        label_visibility="collapsed"
    )

    page = page.split(" ", 1)[1]

    st.divider()

    st.subheader("Profile")

    st.info(
        "👤 Complete your profile to receive "
        "personalized career insights."
    )

    st.divider()

    st.caption(
        "SkillGap AI • Career Intelligence"
    )

    st.caption("© 2026")

st.title("🎓 SkillGap AI")

st.markdown(
    """
    <p class="hero-subtitle">
        Discover your strengths. Identify your skill gaps.
        Build your career.
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

st.header("👤 Build Your Profile")

col1, col2 = st.columns(2)

with col1:

    target_role = st.selectbox(
        "Target Role *",
        encoders["Target_Role"].classes_,
        index=None,
        placeholder="Select your target role"
    )

    degree = st.selectbox(
        "Degree *",
        encoders["Degree"].classes_,
        index=None,
        placeholder="Select your degree"
    )

    college_tier = st.selectbox(
        "College Tier *",
        encoders["College_Tier"].classes_,
        index=None,
        placeholder="Select your college tier"
    )

with col2:

    english_level = st.selectbox(
        "English Level *",
        encoders["English_Level"].classes_,
        index=None,
        placeholder="Select your English level"
    )

    cgpa = st.number_input(
        "CGPA *",
        min_value=0.0,
        max_value=10.0,
        value=0.0,
        step=0.1,
        format="%.1f"
    )

    projects = st.number_input(
        "Projects *",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

st.divider()

st.header("💼 Experience & Core Skills")

col1, col2, col3 = st.columns(3)

with col1:

    internships = st.slider(
        "Internships *",
        min_value=0,
        max_value=5,
        value=0,
        step=1
    )

    dsa = st.slider(
        "DSA Level *",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

with col2:

    communication = st.slider(
        "Communication Level *",
        min_value=0,
        max_value=10,
        value=0,
        step=1
    )

    certifications = st.slider(
        "Certifications *",
        min_value=0,
        max_value=5,
        value=0,
        step=1
    )

with col3:

    python_skill = st.selectbox(
        "Python *",
        ["No", "Yes"],
        index=None,
        placeholder="Select"
    )

    sql_skill = st.selectbox(
        "SQL *",
        ["No", "Yes"],
        index=None,
        placeholder="Select"
    )

    git_skill = st.selectbox(
        "Git *",
        ["No", "Yes"],
        index=None,
        placeholder="Select"
    )

st.divider()

st.header("⭐ Additional Skills")

additional_skills = st.multiselect(
    "Select your additional skills *",
    [
        "Machine Learning",
        "Deep Learning",
        "TensorFlow",
        "PyTorch",
        "NLP",
        "Statistics",
        "Pandas",
        "NumPy",
        "Data Visualization",
        "Scikit-learn",
        "Java",
        "APIs",
        "Databases",
        "Django",
        "Flask",
        "HTML",
        "CSS",
        "JavaScript",
        "React",
        "AWS",
        "Azure",
        "Docker",
        "Linux",
        "Networking",
        "Cloud Computing"
    ],
    placeholder="Select at least one skill"
)

all_fields_filled = all(
    [
        target_role is not None,
        degree is not None,
        college_tier is not None,
        english_level is not None,
        python_skill is not None,
        sql_skill is not None,
        git_skill is not None,
        len(additional_skills) > 0
    ]
)

if not all_fields_filled:

    st.warning(
        "⚠️ Please complete all required fields "
        "before analyzing your profile."
    )

predict = st.button(
    "🚀 Analyze My Career Profile",
    use_container_width=True,
    disabled=not all_fields_filled
)

if predict and all_fields_filled:

    target_role_encoded = (
        encoders["Target_Role"].transform(
            [target_role]
        )[0]
    )

    degree_encoded = (
        encoders["Degree"].transform(
            [degree]
        )[0]
    )

    college_tier_encoded = (
        encoders["College_Tier"].transform(
            [college_tier]
        )[0]
    )

    english_level_encoded = (
        encoders["English_Level"].transform(
            [english_level]
        )[0]
    )

    python_value = (
        1 if python_skill == "Yes" else 0
    )

    sql_value = (
        1 if sql_skill == "Yes" else 0
    )

    git_value = (
        1 if git_skill == "Yes" else 0
    )

    technical_score = (
        python_value
        + sql_value
        + git_value
        + dsa / 10
    )

    experience_score = (
        projects
        + internships
    )

    academic_score = (
        cgpa * 10
    )

    input_df = pd.DataFrame(
        {
            "Target_Role": [target_role_encoded],
            "Degree": [degree_encoded],
            "College_Tier": [college_tier_encoded],
            "English_Level": [english_level_encoded],
            "CGPA": [cgpa],
            "Projects": [projects],
            "Internships": [internships],
            "Python": [python_value],
            "SQL": [sql_value],
            "Git": [git_value],
            "DSA": [dsa],
            "Communication": [communication],
            "Certifications": [certifications],
            "Technical_Score": [technical_score],
            "Experience_Score": [experience_score],
            "Academic_Score": [academic_score]
        }
    )

    if hasattr(scaler, "feature_names_in_"):

        scaler_columns = list(
            scaler.feature_names_in_
        )

    else:

        scaler_columns = [
            "CGPA",
            "Projects",
            "Internships",
            "DSA",
            "Communication",
            "Certifications",
            "Technical_Score",
            "Experience_Score",
            "Academic_Score"
        ]

    missing_scaler_columns = [
        column
        for column in scaler_columns
        if column not in input_df.columns
    ]

    if missing_scaler_columns:

        st.error(
            "Scaler feature mismatch: "
            + ", ".join(
                missing_scaler_columns
            )
        )

        st.stop()

    input_df[scaler_columns] = (
        scaler.transform(
            input_df[scaler_columns]
        )
    )

    if hasattr(model, "feature_names_in_"):

        model_columns = list(
            model.feature_names_in_
        )

    else:

        model_columns = [
            "Target_Role",
            "Degree",
            "College_Tier",
            "English_Level",
            "CGPA",
            "Projects",
            "Internships",
            "Python",
            "SQL",
            "Git",
            "DSA",
            "Communication",
            "Certifications",
            "Technical_Score",
            "Experience_Score",
            "Academic_Score"
        ]

    missing_model_columns = [
        column
        for column in model_columns
        if column not in input_df.columns
    ]

    if missing_model_columns:

        st.error(
            "Model feature mismatch: "
            + ", ".join(
                missing_model_columns
            )
        )

        st.stop()

    input_for_model = input_df[
        model_columns
    ]

    prediction = model.predict(
        input_for_model
    )[0]

    prediction = max(
        0,
        min(
            100,
            round(
                float(prediction),
                2
            )
        )
    )

    user_skills = []

    if python_skill == "Yes":
        user_skills.append("Python")

    if sql_skill == "Yes":
        user_skills.append("SQL")

    if git_skill == "Yes":
        user_skills.append("Git")

    user_skills.extend(
        additional_skills
    )

    role_results = (
        calculate_role_similarity(
            user_skills
        )
    )

    best_role = (
        role_results[0]["Role"]
    )

    matched_skills, missing_skills = (
        get_skill_gap(
            user_skills,
            best_role
        )
    )

    recommendations = (
        get_recommendations(
            missing_skills
        )
    )

    st.session_state["prediction"] = prediction
    st.session_state["role_results"] = role_results
    st.session_state["best_role"] = best_role
    st.session_state["matched_skills"] = matched_skills
    st.session_state["missing_skills"] = missing_skills
    st.session_state["recommendations"] = recommendations


if "prediction" in st.session_state:

    prediction = st.session_state["prediction"]
    role_results = st.session_state["role_results"]
    best_role = st.session_state["best_role"]
    matched_skills = st.session_state["matched_skills"]
    missing_skills = st.session_state["missing_skills"]
    recommendations = st.session_state["recommendations"]

    high_priority = [
        r for r in recommendations
        if r["Priority"] == "High"
    ]

    medium_priority = [
        r for r in recommendations
        if r["Priority"] == "Medium"
    ]

    low_priority = [
        r for r in recommendations
        if r["Priority"] == "Low"
    ]

    if page == "Dashboard":

        st.header(
            "📊 Your Career Dashboard"
        )

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Placement Readiness",
                f"{prediction}/100"
            )

        with col2:

            with st.container(border=True):

                st.markdown(
                    "#### Best Career Match"
                )

                st.markdown(
                    f"### {best_role}"
                )

        with col3:

            best_match = (
                role_results[0]["Match"]
            )

            st.metric(
                "Compatibility",
                f"{best_match}%"
            )

        st.progress(
            min(
                max(
                    prediction / 100,
                    0
                ),
                1
            )
        )

        if prediction >= 85:

            st.success(
                "🎉 Excellent! Your profile shows "
                "strong placement readiness."
            )

        elif prediction >= 70:

            st.success(
                "👍 Good progress! Your profile is "
                "on the right track."
            )

        elif prediction >= 55:

            st.warning(
                "⚠️ You're making progress. A few "
                "improvements can strengthen your profile."
            )

        else:

            st.error(
                "📌 Your profile needs improvement "
                "before you're placement ready."
            )

        st.divider()

        st.subheader(
            "🎯 Recommended Career Paths"
        )

        for index, result in enumerate(
            role_results[:3],
            start=1
        ):

            st.info(
                f"#{index} **{result['Role']}** — "
                f"{result['Match']}% compatibility"
            )

        st.divider()

        st.subheader(
            "🔍 Top Skill Gaps"
        )

        if missing_skills:

            gap_columns = st.columns(
                min(
                    len(missing_skills[:4]),
                    4
                )
            )

            for index, skill in enumerate(
                missing_skills[:4]
            ):

                with gap_columns[index]:

                    st.warning(
                        f"📌 {skill}"
                    )

        else:

            st.success(
                "🎉 No major skill gaps detected."
            )

        st.divider()

        st.subheader(
            "🧭 What Should You Focus On?"
        )

        if missing_skills:

            st.write(
                "Your immediate focus should be:"
            )

            st.markdown(
                "\n".join(
                    [
                        f"- **{skill}**"
                        for skill in missing_skills[:3]
                    ]
                )
            )

            st.info(
                "💡 Open **Recommendations** from "
                "the sidebar to see the complete "
                "learning plan, projects and weekly plan."
            )

        else:

            st.success(
                "Your current profile is strong. "
                "Focus on advanced projects, DSA "
                "and interview preparation."
            )

    elif page == "Career Analysis":

        st.header(
            "🎯 Career Analysis"
        )

        st.success(
            f"Your strongest career direction "
            f"is **{best_role}**."
        )

        st.subheader(
            "Career Match Analysis"
        )

        for index, result in enumerate(
            role_results[:5],
            start=1
        ):

            st.write(
                f"**#{index} {result['Role']}**"
            )

            st.progress(
                min(
                    max(
                        result["Match"] / 100,
                        0
                    ),
                    1
                )
            )

            st.caption(
                f"{result['Match']}% compatibility"
            )

        st.divider()

        st.subheader(
            "📈 Career Match Summary"
        )

        if role_results:

            top_role = role_results[0]

            st.info(
                f"Your strongest match is "
                f"**{top_role['Role']}** with "
                f"**{top_role['Match']}% compatibility**."
            )

    elif page == "Skill Gap":

        st.header(
            "🔍 Skill Gap Analysis"
        )

        st.write(
            f"Analysis for **{best_role}**"
        )

        col1, col2 = st.columns(2)

        with col1:

            st.subheader(
                "✅ Your Strengths"
            )

            if matched_skills:

                for skill in matched_skills:

                    st.success(
                        skill
                    )

            else:

                st.info(
                    "No matching skills found."
                )

        with col2:

            st.subheader(
                "📌 Skills to Develop"
            )

            if missing_skills:

                for skill in missing_skills:

                    st.warning(
                        skill
                    )

            else:

                st.success(
                    "No major skill gaps detected."
                )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Skills You Have",
                len(matched_skills)
            )

        with col2:

            st.metric(
                "Skills to Develop",
                len(missing_skills)
            )

    elif page == "Recommendations":

        st.header(
            "💡 Your Personalized Career Plan"
        )

        st.write(
            f"Career direction: **{best_role}**"
        )

        if missing_skills:

            if high_priority:

                st.subheader(
                    "🔴 High Priority — Focus First"
                )

                for recommendation in high_priority:

                    with st.container(border=True):

                        st.markdown(
                            f"### "
                            f"{recommendation['Skill']}"
                        )

                        st.write(
                            f"**🎯 Focus:** "
                            f"{recommendation['Focus']}"
                        )

                        st.write(
                            f"**📚 What to do:** "
                            f"{recommendation['Action']}"
                        )

                        st.write(
                            f"**🛠️ Practice / Project:** "
                            f"{recommendation['Project']}"
                        )

            if medium_priority:

                st.subheader(
                    "🟡 Medium Priority — Build Next"
                )

                for recommendation in medium_priority:

                    with st.container(border=True):

                        st.markdown(
                            f"### "
                            f"{recommendation['Skill']}"
                        )

                        st.write(
                            f"**🎯 Focus:** "
                            f"{recommendation['Focus']}"
                        )

                        st.write(
                            f"**📚 What to do:** "
                            f"{recommendation['Action']}"
                        )

                        st.write(
                            f"**🛠️ Practice / Project:** "
                            f"{recommendation['Project']}"
                        )

            if low_priority:

                st.subheader(
                    "🔵 Low Priority — Improve Later"
                )

                for recommendation in low_priority:

                    with st.container(border=True):

                        st.markdown(
                            f"### "
                            f"{recommendation['Skill']}"
                        )

                        st.write(
                            f"**🎯 Focus:** "
                            f"{recommendation['Focus']}"
                        )

                        st.write(
                            f"**📚 What to do:** "
                            f"{recommendation['Action']}"
                        )

                        st.write(
                            f"**🛠️ Practice / Project:** "
                            f"{recommendation['Project']}"
                        )

        else:

            st.success(
                "🎉 Excellent! Your current skills cover "
                "the main requirements for this career direction."
            )

        st.divider()

        st.subheader(
            "🗺️ Recommended Learning Strategy"
        )

        if missing_skills:

            st.markdown(
                """
                **1. Strengthen your fundamentals**

                Start with the high-priority missing skills.

                **2. Practice consistently**

                Combine learning with coding problems,
                exercises and practical tasks.

                **3. Build projects**

                Use the skills you learn in practical projects.

                **4. Improve DSA**

                Continue solving arrays, strings, hashing,
                sorting, searching, sliding window,
                recursion and basic DP.

                **5. Prepare for interviews**

                Focus on SQL, CS fundamentals,
                aptitude, resume preparation
                and interview questions.
                """
            )

        else:

            st.markdown(
                """
                Your profile is already strong.

                Focus next on:

                - Advanced projects
                - DSA and problem solving
                - System design fundamentals
                - Resume improvement
                - Mock interviews
                - Role-specific interview preparation
                """
            )

        st.divider()

        st.subheader(
            "🎯 Where Should You Focus Most?"
        )

        if high_priority:

            focus_skills = [
                recommendation["Skill"]
                for recommendation in high_priority[:3]
            ]

            st.info(
                "Your immediate focus should be: "
                + ", ".join(focus_skills)
                + "."
            )

        elif missing_skills:

            st.info(
                "Start by improving your missing skills "
                "in order of importance."
            )

        else:

            st.success(
                "Focus on advanced projects and "
                "interview preparation."
            )

        st.divider()

        st.subheader(
            "📅 Suggested Weekly Plan"
        )

        weekly_plan = pd.DataFrame(
            {
                "Day": [
                    "Monday",
                    "Tuesday",
                    "Wednesday",
                    "Thursday",
                    "Friday",
                    "Saturday",
                    "Sunday"
                ],
                "Focus": [
                    "Learn a high-priority skill",
                    "Practice problems and exercises",
                    "Continue skill development",
                    "Build a practical feature",
                    "DSA + SQL practice",
                    "Work on your project",
                    "Revision + mock interview"
                ]
            }
        )

        st.dataframe(
            weekly_plan,
            use_container_width=True,
            hide_index=True
        )

else:

    st.info(
        "Complete your profile above and select "
        "**Analyze My Career Profile** to see your "
        "personalized career insights."
    ) 