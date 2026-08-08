import pandas as pd
import random

roles = [
    "AI Engineer",
    "Machine Learning Engineer",
    "Data Scientist",
    "Data Analyst",
    "Backend Developer",
    "Frontend Developer",
    "Full Stack Developer",
    "Cloud Engineer"
]

degrees = [
    "B.Tech",
    "BCA",
    "MCA",
    "B.Sc"
]

english_levels = [
    "Basic",
    "Intermediate",
    "Advanced"
]

college_tiers = [
    "Tier 1",
    "Tier 2",
    "Tier 3"
]

students = []

for i in range(1000):

    role = random.choice(roles)

    if role in ["AI Engineer", "Machine Learning Engineer"]:

        python = 1
        sql = random.randint(0, 1)
        git = 1
        dsa = random.randint(7, 10)
        projects = random.randint(3, 6)
        internships = random.randint(1, 2)

    elif role == "Data Scientist":

        python = 1
        sql = random.randint(0, 1)
        git = 1
        dsa = random.randint(6, 10)
        projects = random.randint(3, 6)
        internships = random.randint(1, 2)

    elif role == "Data Analyst":

        python = random.randint(0, 1)
        sql = 1
        git = random.randint(0, 1)
        dsa = random.randint(4, 8)
        projects = random.randint(2, 5)
        internships = random.randint(0, 2)

    elif role in ["Backend Developer", "Full Stack Developer"]:

        python = random.randint(0, 1)
        sql = 1
        git = 1
        dsa = random.randint(6, 10)
        projects = random.randint(3, 6)
        internships = random.randint(0, 2)

    else:

        python = random.randint(0, 1)
        sql = random.randint(0, 1)
        git = 1
        dsa = random.randint(3, 8)
        projects = random.randint(2, 6)
        internships = random.randint(0, 2)

    cgpa = round(random.uniform(6.0, 10.0), 2)
    communication = random.randint(4, 10)
    certifications = random.randint(0, 5) 

    if role in ["AI Engineer", "Machine Learning Engineer"]:

        readiness = (
            (cgpa / 10) * 20 +
            (projects / 6) * 15 +
            (internships / 2) * 10 +
            python * 15 +
            sql * 5 +
            git * 5 +
            (dsa / 10) * 20 +
            (communication / 10) * 5 +
            (certifications / 5) * 5
        )

    elif role == "Data Scientist":

        readiness = (
            (cgpa / 10) * 20 +
            (projects / 6) * 15 +
            (internships / 2) * 10 +
            python * 12 +
            sql * 8 +
            git * 5 +
            (dsa / 10) * 15 +
            (communication / 10) * 10 +
            (certifications / 5) * 5
        )

    elif role == "Data Analyst":

        readiness = (
            (cgpa / 10) * 15 +
            (projects / 6) * 10 +
            (internships / 2) * 10 +
            python * 8 +
            sql * 20 +
            git * 5 +
            (dsa / 10) * 8 +
            (communication / 10) * 19 +
            (certifications / 5) * 5
        )

    elif role in ["Backend Developer", "Full Stack Developer"]:

        readiness = (
            (cgpa / 10) * 18 +
            (projects / 6) * 18 +
            (internships / 2) * 12 +
            python * 8 +
            sql * 10 +
            git * 10 +
            (dsa / 10) * 14 +
            (communication / 10) * 5 +
            (certifications / 5) * 5
        )

    elif role == "Frontend Developer":

        readiness = (
            (cgpa / 10) * 15 +
            (projects / 6) * 20 +
            (internships / 2) * 10 +
            python * 5 +
            sql * 5 +
            git * 15 +
            (dsa / 10) * 10 +
            (communication / 10) * 15 +
            (certifications / 5) * 5
        )

    else:

        readiness = (
            (cgpa / 10) * 18 +
            (projects / 6) * 15 +
            (internships / 2) * 12 +
            python * 8 +
            sql * 5 +
            git * 12 +
            (dsa / 10) * 10 +
            (communication / 10) * 10 +
            (certifications / 5) * 10
        )

    if internships >= 2 and projects >= 5:
        readiness += 5

    if cgpa < 6.5:
        readiness -= 8

    if dsa >= 9 and python == 1:
        readiness += 4

    if communication < 5:
        readiness -= 5

    if certifications >= 4 and internships >= 1:
        readiness += 3

    if role == "AI Engineer" and python == 1 and dsa >= 9:
        readiness += 4

    if role == "Machine Learning Engineer" and python == 1 and dsa >= 9:
        readiness += 4

    if role == "Data Scientist" and sql == 1 and python == 1:
        readiness += 3

    if role == "Backend Developer" and git == 1 and sql == 1:
        readiness += 3

    if role == "Frontend Developer" and communication >= 8 and projects >= 4:
        readiness += 4

    if role == "Full Stack Developer" and python == 1 and sql == 1 and git == 1:
        readiness += 5

    if role == "Cloud Engineer" and certifications >= 4:
        readiness += 4

    readiness = max(0, min(100, round(readiness))) 

    student = {
        "Student_ID": f"S{i + 1:04d}",
        "Target_Role": role,
        "Degree": random.choice(degrees),
        "College_Tier": random.choice(college_tiers),
        "English_Level": random.choice(english_levels),
        "CGPA": cgpa,
        "Projects": projects,
        "Internships": internships,
        "Python": python,
        "SQL": sql,
        "Git": git,
        "DSA": dsa,
        "Communication": communication,
        "Certifications": certifications,
        "Readiness_Score": readiness
    }

    students.append(student)

df = pd.DataFrame(students) 

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

df.to_csv("data/student_data.csv", index=False)

print("\nDataset Created Successfully!")
print("Saved as: data/student_data.csv") 