# Panda's Mini Project:

import os
import pandas as pd

folder = os.path.dirname(__file__)
csv_path = os.path.join(folder, "student_performance.csv")

df = pd.read_csv(csv_path)

# Display complete dataset:
print("Student Performance Dataset")
print(df)

# Display first 5 rows:
print("\nFirst 5 Rows")
print(df.head())

# Display last 5 rows:
print("\nLast 5 Rows")
print(df.tail())

# Shape of dataset:
print("\nShape of Dataset")
print(df.shape)

# Column names:
print("\nColumn Names")
print(df.columns)

# Data types:
print("\nData Types")
print(df.dtypes)

# Dataset information:
print("\nDataset Information")
df.info()

# Statistical summary:
print("\nStatistical Summary")
print(df.describe())

# ----------------------------
# Data Cleaning
# ----------------------------

print("\nMissing Values")
print(df.isnull())

print("\nMissing Values Count")
print(df.isnull().sum())

# Calculate average values:

avg_age = df["Age"].mean()
avg_marks = df["Marks"].mean()
avg_attendance = df["Attendance"].mean()

# Fill missing values:

df["Age"] = df["Age"].fillna(avg_age)
df["Marks"] = df["Marks"].fillna(avg_marks)
df["Attendance"] = df["Attendance"].fillna(avg_attendance)

print("\nDataset After Filling Missing Values")
print(df)

print("\nChecking Missing Values Again")
print(df.isnull().sum())
# ----------------------------
# Duplicate Records
# ----------------------------

print("\nDuplicate Records")
print(df.duplicated())

print("\nNumber of Duplicate Records")
print(df.duplicated().sum())

# Remove duplicate rows
df = df.drop_duplicates()

print("\nDataset After Removing Duplicates")
print(df)

# ----------------------------
# Data Selection
# ----------------------------

print("\nName Column")
print(df["Name"])

print("\nMarks Column")
print(df["Marks"])

print("\nName and Marks")
print(df[["Name", "Marks"]])

print("\nName, City and Course")
print(df[["Name", "City", "Course"]])

# ----------------------------
# Data Filtering
# ----------------------------

print("\nStudents with Marks Greater Than 80")
high_marks = df[df["Marks"] > 80]
print(high_marks)

print("\nStudents with Marks Less Than 70")
low_marks = df[df["Marks"] < 70]
print(low_marks)

print("\nStudents from Pune")
pune_students = df[df["City"] == "Pune"]
print(pune_students)

print("\nStudents from Mumbai")
mumbai_students = df[df["City"] == "Mumbai"]
print(mumbai_students)

print("\nFemale Students")
female_students = df[df["Gender"] == "Female"]
print(female_students)

print("\nMale Students")
male_students = df[df["Gender"] == "Male"]
print(male_students)

print("\nStudents Enrolled in AI Course")
ai_students = df[df["Course"] == "AI"]
print(ai_students)

print("\nStudents Enrolled in Python Course")
python_students = df[df["Course"] == "Python"]
print(python_students)

print("\nStudents with Attendance Greater Than 90")
attendance_students = df[df["Attendance"] > 90]
print(attendance_students)

print("\nStudents with Marks Between 70 and 90")
marks_students = df[(df["Marks"] >= 70) & (df["Marks"] <= 90)]
print(marks_students)

print("\nMale Students from Pune")
male_pune = df[(df["Gender"] == "Male") & (df["City"] == "Pune")]
print(male_pune)

print("\nFemale Students with Marks Greater Than 85")
female_marks = df[(df["Gender"] == "Female") & (df["Marks"] > 85)]
print(female_marks)
# ----------------------------
# Sorting
# ----------------------------

print("\nMarks in Ascending Order")
marks_asc = df.sort_values("Marks")
print(marks_asc)

print("\nMarks in Descending Order")
marks_desc = df.sort_values("Marks", ascending=False)
print(marks_desc)

print("\nAttendance from Highest to Lowest")
attendance_desc = df.sort_values("Attendance", ascending=False)
print(attendance_desc)

print("\nAge from Lowest to Highest")
age_asc = df.sort_values("Age")
print(age_asc)

# ----------------------------
# Unique Values
# ----------------------------

print("\nUnique Cities")
print(df["City"].unique())

print("\nUnique Courses")
print(df["Course"].unique())

print("\nUnique Gender")
print(df["Gender"].unique())

print("\nUnique Purchased Values")
print(df["Purchased"].unique())

# ----------------------------
# Value Counts
# ----------------------------

print("\nStudents in Each City")
print(df["City"].value_counts())

print("\nStudents in Each Course")
print(df["Course"].value_counts())

print("\nMale and Female Students")
print(df["Gender"].value_counts())

print("\nPurchased (Yes/No)")
print(df["Purchased"].value_counts())

# ----------------------------
# GroupBy Analysis
# ----------------------------

print("\nAverage Marks by Course")
avg_marks = df.groupby("Course")["Marks"].mean()
print(avg_marks)

print("\nAverage Attendance by Course")
avg_attendance = df.groupby("Course")["Attendance"].mean()
print(avg_attendance)

print("\nTotal Marks by Course")
total_marks = df.groupby("Course")["Marks"].sum()
print(total_marks)

print("\nMaximum Marks by Course")
max_marks = df.groupby("Course")["Marks"].max()
print(max_marks)

print("\nMinimum Marks by Course")
min_marks = df.groupby("Course")["Marks"].min()
print(min_marks)

print("\nTotal Students by Course")
student_count = df.groupby("Course")["Student_ID"].count()
print(student_count)

print("\nAverage Marks by Gender")
gender_marks = df.groupby("Gender")["Marks"].mean()
print(gender_marks)

print("\nAverage Attendance by City")
city_attendance = df.groupby("City")["Attendance"].mean()
print(city_attendance)
# ----------------------------
# Aggregation Functions
# ----------------------------

print("\nAggregation by Course")

course_data = df.groupby("Course")

print(course_data["Marks"].agg(["sum", "mean", "min", "max", "count"]))

# ----------------------------
# Correlation
# ----------------------------

print("\nCorrelation Between Numerical Columns")

corr = df.select_dtypes(include="number").corr()

print(corr)

print("\nHighest Positive Correlation")

highest = corr.where(corr != 1).max().max()
print(highest)

print("\nLowest Correlation")

lowest = corr.min().min()
print(lowest)

# ----------------------------
# Manual Encoding
# ----------------------------

df["Gender"] = df["Gender"].map({
    "Male": 1,
    "Female": 0
})

df["Purchased"] = df["Purchased"].map({
    "Yes": 1,
    "No": 0
})

print("\nDataset After Manual Encoding")
print(df.head())

# ----------------------------
# One Hot Encoding
# ----------------------------

df = pd.get_dummies(df, columns=["City", "Course"], dtype=int)

print("\nDataset After One Hot Encoding")
print(df.head())

# ----------------------------
# Feature Selection
# ----------------------------

X = df[["Age", "Attendance", "Marks", "Gender"]]

y = df["Purchased"]

print("\nFeatures")
print(X)

print("\nTarget")
print(y)

# ----------------------------
# Save Cleaned Dataset
# ----------------------------

df.to_csv("cleaned_student_performance.csv", index=False)

print("\nDataset Saved Successfully!")