from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROLE_SKILLS = {
    "AI Engineer": {
        "skills": [
            "Python",
            "Machine Learning",
            "Deep Learning",
            "TensorFlow",
            "PyTorch",
            "SQL",
            "Git",
            "NLP"
        ]
    },

    "Data Scientist": {
        "skills": [
            "Python",
            "Machine Learning",
            "Statistics",
            "SQL",
            "Pandas",
            "NumPy",
            "Data Visualization",
            "Git"
        ]
    },

    "Machine Learning Engineer": {
        "skills": [
            "Python",
            "Machine Learning",
            "Deep Learning",
            "Scikit-learn",
            "TensorFlow",
            "PyTorch",
            "SQL",
            "Git"
        ]
    },

    "Backend Developer": {
        "skills": [
            "Python",
            "Java",
            "SQL",
            "APIs",
            "Databases",
            "Git",
            "Django",
            "Flask"
        ]
    },

    "Frontend Developer": {
        "skills": [
            "HTML",
            "CSS",
            "JavaScript",
            "React",
            "Git",
            "APIs"
        ]
    },

    "Cloud Engineer": {
        "skills": [
            "AWS",
            "Azure",
            "Docker",
            "Linux",
            "Networking",
            "Git",
            "Cloud Computing"
        ]
    }
}


def create_skill_text(skills):

    return " ".join(skills)


def calculate_role_similarity(user_skills):

    user_text = create_skill_text(user_skills)

    role_names = list(ROLE_SKILLS.keys())

    role_texts = [
        create_skill_text(
            ROLE_SKILLS[role]["skills"]
        )
        for role in role_names
    ]

    documents = [user_text] + role_texts

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        documents
    )

    user_vector = vectors[0]

    role_vectors = vectors[1:]

    similarities = cosine_similarity(
        user_vector,
        role_vectors
    )[0]

    results = []

    for role, similarity in zip(
        role_names,
        similarities
    ):

        results.append({
            "Role": role,
            "Match": round(
                float(similarity) * 100,
                2
            )
        })

    results.sort(
        key=lambda x: x["Match"],
        reverse=True
    )

    return results


def get_skill_gap(
    user_skills,
    role
):

    user_skills_lower = {
        skill.lower()
        for skill in user_skills
    }

    required_skills = ROLE_SKILLS[
        role
    ]["skills"]

    matched_skills = []

    missing_skills = []

    for skill in required_skills:

        if skill.lower() in user_skills_lower:

            matched_skills.append(skill)

        else:

            missing_skills.append(skill)

    return (
        matched_skills,
        missing_skills
    )


def get_recommendations(missing_skills):

    skill_plan = {

        "Python": {
            "Priority": "High",
            "Focus": "Python fundamentals and problem solving",
            "Action": "Practice functions, OOP, data structures, file handling and solve coding problems regularly.",
            "Project": "Build a Python-based automation or data analysis project."
        },

        "SQL": {
            "Priority": "High",
            "Focus": "SQL and database querying",
            "Action": "Focus on SELECT, JOIN, GROUP BY, subqueries, aggregate functions and window functions.",
            "Project": "Build a database-backed application and practice SQL queries."
        },

        "Git": {
            "Priority": "Medium",
            "Focus": "Version control and GitHub",
            "Action": "Learn branching, commits, merge, pull requests and resolving conflicts.",
            "Project": "Maintain your projects on GitHub with meaningful commits."
        },

        "Machine Learning": {
            "Priority": "High",
            "Focus": "Machine learning fundamentals",
            "Action": "Study supervised learning, regression, classification, model evaluation and feature engineering.",
            "Project": "Build an end-to-end ML project with preprocessing, training and evaluation."
        },

        "Deep Learning": {
            "Priority": "High",
            "Focus": "Neural networks and deep learning",
            "Action": "Learn neural networks, backpropagation, CNNs and model training.",
            "Project": "Build an image or text classification project."
        },

        "NLP": {
            "Priority": "High",
            "Focus": "Natural language processing",
            "Action": "Learn text preprocessing, TF-IDF, embeddings, similarity and classification.",
            "Project": "Build a resume or job-description matching system."
        },

        "Statistics": {
            "Priority": "Medium",
            "Focus": "Statistics for data science",
            "Action": "Focus on probability, distributions, correlation, hypothesis testing and descriptive statistics.",
            "Project": "Perform statistical analysis on a real-world dataset."
        },

        "Pandas": {
            "Priority": "High",
            "Focus": "Data manipulation",
            "Action": "Practice filtering, grouping, merging, aggregation and handling missing data.",
            "Project": "Analyze a real-world dataset using Pandas."
        },

        "NumPy": {
            "Priority": "Medium",
            "Focus": "Numerical computing",
            "Action": "Practice arrays, vectorization, indexing and mathematical operations.",
            "Project": "Use NumPy in a data-analysis or ML project."
        },

        "Data Visualization": {
            "Priority": "Medium",
            "Focus": "Data storytelling",
            "Action": "Learn Matplotlib, charts, dashboards and how to communicate insights.",
            "Project": "Create a visual analytics dashboard."
        },

        "Scikit-learn": {
            "Priority": "High",
            "Focus": "ML implementation",
            "Action": "Practice preprocessing, pipelines, model training, cross-validation and evaluation.",
            "Project": "Build and deploy a complete ML pipeline."
        },

        "Java": {
            "Priority": "High",
            "Focus": "Java programming and DSA",
            "Action": "Strengthen OOP, collections, exception handling and solve DSA problems.",
            "Project": "Build a Java application using OOP and collections."
        },

        "JavaScript": {
            "Priority": "High",
            "Focus": "Modern JavaScript",
            "Action": "Learn ES6+, functions, arrays, objects, promises, async/await and APIs.",
            "Project": "Build an interactive web application."
        },

        "React": {
            "Priority": "High",
            "Focus": "Frontend development",
            "Action": "Learn components, props, state, hooks, routing and API integration.",
            "Project": "Build a complete React frontend connected to an API."
        },

        "HTML": {
            "Priority": "Medium",
            "Focus": "Web fundamentals",
            "Action": "Learn semantic HTML, forms, accessibility and page structure.",
            "Project": "Create a responsive portfolio website."
        },

        "CSS": {
            "Priority": "Medium",
            "Focus": "Responsive UI design",
            "Action": "Practice Flexbox, Grid, responsive layouts, animations and modern styling.",
            "Project": "Create a responsive professional portfolio."
        },

        "APIs": {
            "Priority": "High",
            "Focus": "API development and integration",
            "Action": "Learn REST APIs, HTTP methods, JSON, authentication and API integration.",
            "Project": "Build an application consuming a public REST API."
        },

        "Databases": {
            "Priority": "High",
            "Focus": "Database management",
            "Action": "Learn database design, CRUD operations, indexing and query optimization.",
            "Project": "Build a full-stack application with a database."
        },

        "Django": {
            "Priority": "Medium",
            "Focus": "Python backend development",
            "Action": "Learn models, views, URLs, authentication and REST APIs.",
            "Project": "Build a Django backend for a web application."
        },

        "Flask": {
            "Priority": "Medium",
            "Focus": "Lightweight backend development",
            "Action": "Learn routes, APIs, request handling and database integration.",
            "Project": "Create a REST API using Flask."
        },

        "AWS": {
            "Priority": "Medium",
            "Focus": "Cloud fundamentals",
            "Action": "Learn EC2, S3, IAM, networking and basic deployment.",
            "Project": "Deploy one of your applications on AWS."
        },

        "Azure": {
            "Priority": "Medium",
            "Focus": "Cloud fundamentals",
            "Action": "Learn Azure compute, storage, identity and deployment basics.",
            "Project": "Deploy a small application using Azure."
        },

        "Docker": {
            "Priority": "Medium",
            "Focus": "Containerization",
            "Action": "Learn images, containers, Dockerfiles and Docker Compose.",
            "Project": "Containerize your full-stack application."
        },

        "Linux": {
            "Priority": "Medium",
            "Focus": "Linux and command line",
            "Action": "Practice file management, permissions, processes, networking and shell commands.",
            "Project": "Use Linux while deploying a web or ML application."
        },

        "Cloud Computing": {
            "Priority": "Medium",
            "Focus": "Cloud architecture",
            "Action": "Understand compute, storage, databases, networking and deployment.",
            "Project": "Deploy an end-to-end application on a cloud platform."
        }
    }

    recommendations = []

    for skill in missing_skills:

        if skill in skill_plan:

            plan = skill_plan[skill]

            recommendations.append({
                "Skill": skill,
                "Priority": plan["Priority"],
                "Focus": plan["Focus"],
                "Action": plan["Action"],
                "Project": plan["Project"]
            })

        else:

            recommendations.append({
                "Skill": skill,
                "Priority": "Medium",
                "Focus": f"Build your {skill} fundamentals",
                "Action": f"Learn the core concepts of {skill} and practice them consistently.",
                "Project": f"Build a small practical project using {skill}."
            })

    priority_order = {
        "High": 0,
        "Medium": 1,
        "Low": 2
    }

    recommendations.sort(
        key=lambda x: priority_order.get(
            x["Priority"],
            3
        )
    )

    return recommendations 