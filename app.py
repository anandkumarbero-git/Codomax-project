# ==========================================
# STUDENT GRADE ANALYZER USING PYTHON
# ==========================================

def calculate_grade(average):
    """Calculate grade based on average marks."""

    if average >= 90:
        return "A+"
    elif average >= 80:
        return "A"
    elif average >= 70:
        return "B"
    elif average >= 60:
        return "C"
    elif average >= 50:
        return "D"
    elif average >= 33:
        return "E"
    else:
        return "F"


def analyze_student():
    print("\n====================================")
    print("       STUDENT GRADE ANALYZER")
    print("====================================")

    # Student information
    name = input("\nEnter Student Name: ").strip()

    while not name:
        print("Name cannot be empty.")
        name = input("Enter Student Name: ").strip()

    roll_number = input("Enter Roll Number: ").strip()

    # Number of subjects
    while True:
        try:
            num_subjects = int(input("Enter Number of Subjects: "))

            if num_subjects > 0:
                break
            else:
                print("Enter at least one subject.")

        except ValueError:
            print("Please enter a valid number.")

    # Store marks in dictionary
    subjects = {}

    print("\nEnter Subject Names and Marks")
    print("------------------------------------")

    for i in range(num_subjects):

        subject = input(f"\nEnter Subject {i + 1} Name: ").strip()

        while not subject or subject in subjects:
            if not subject:
                print("Subject name cannot be empty.")
            else:
                print("Subject already exists.")

            subject = input("Enter another subject name: ").strip()

        while True:
            try:
                marks = float(
                    input(f"Enter marks in {subject} (0-100): ")
                )

                if 0 <= marks <= 100:
                    subjects[subject] = marks
                    break
                else:
                    print("Marks must be between 0 and 100.")

            except ValueError:
                print("Please enter valid numeric marks.")

    # Calculations
    total_marks = sum(subjects.values())

    average_marks = total_marks / num_subjects

    percentage = (total_marks / (num_subjects * 100)) * 100

    # Check pass/fail
    failed_subjects = []

    for subject, marks in subjects.items():
        if marks < 33:
            failed_subjects.append(subject)

    if len(failed_subjects) == 0:
        result = "PASS"
    else:
        result = "FAIL"

    # Calculate grade
    grade = calculate_grade(average_marks)

    # Performance remarks
    if average_marks >= 90:
        remarks = "Outstanding Performance!"
    elif average_marks >= 80:
        remarks = "Excellent Performance!"
    elif average_marks >= 70:
        remarks = "Very Good Performance!"
    elif average_marks >= 60:
        remarks = "Good Performance!"
    elif average_marks >= 50:
        remarks = "Average Performance!"
    elif average_marks >= 33:
        remarks = "Needs Improvement!"
    else:
        remarks = "Poor Performance. Work Hard!"

    # Display report
    print("\n\n====================================")
    print("          STUDENT REPORT")
    print("====================================")

    print(f"Student Name : {name}")
    print(f"Roll Number  : {roll_number}")

    print("\nSubject-wise Marks:")
    print("------------------------------------")

    for subject, marks in subjects.items():
        print(f"{subject:<20} : {marks:.2f}/100")

    print("------------------------------------")
    print(f"Total Marks  : {total_marks:.2f}/{num_subjects * 100}")
    print(f"Average      : {average_marks:.2f}")
    print(f"Percentage   : {percentage:.2f}%")
    print(f"Grade        : {grade}")
    print(f"Result       : {result}")

    if failed_subjects:
        print("Failed Subjects:", ", ".join(failed_subjects))
    else:
        print("Failed Subjects: None")

    print("\nPerformance:", remarks)

    print("====================================")
    print("       REPORT GENERATED SUCCESSFULLY")
    print("====================================")


# Main program
def main():

    while True:

        analyze_student()

        choice = input(
            "\nDo you want to analyze another student? (yes/no): "
        ).strip().lower()

        if choice != "yes":
            print("\nThank you for using Student Grade Analyzer!")
            break


if __name__ == "__main__":
    main()
