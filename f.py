import csv
def grade(x:int):
    if x>=90:
        return "A"
    elif x>=80:
        return "B"
    elif x>=70:
        return "C"
    elif x>=60:
        return "D"
    else:
        return "F"
with open("students.csv", "r", newline="") as file:
    reader = csv.DictReader(file)

    # print(reader)
    for student in reader:
        print(student)
        total_marks=int(student[" m1"])+int(student[" m2"])+int(student[" m3"])
        print(total_marks)
        print(total_marks/3)
        print(grade(total_marks/3))