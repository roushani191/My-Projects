from flask import Flask, render_template, request, redirect
import mysql.connector

app = Flask(__name__)

#  DATABASE CONNECTION 
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="password",   
    database="exam_stress_tracker"
)
cursor = db.cursor()

#  HOME 
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/register", methods=["POST"])
def register():
    name = request.form["name"]
    email = request.form["email"]
    branch = request.form["branch"]
    semester = request.form["semester"]

    cursor.execute(
        "INSERT INTO student(name,email,branch,semester) VALUES (%s,%s,%s,%s)",
        (name, email, branch, semester)
    )
    db.commit()

    return redirect("/stress")

# STRESS ASSESSMENT 
@app.route("/stress", methods=["GET", "POST"])
def stress():
    if request.method == "POST":
        q1 = int(request.form["q1"])
        q2 = int(request.form["q2"])
        q3 = int(request.form["q3"])
        q4 = int(request.form["q4"])
        q5 = int(request.form["q5"])

        score = q1 + q2 + q3 + q4 + q5

        if score <= 10:
            level = "Low"
            suggestion = "Maintain regular study habits and healthy sleep."
        elif score <= 20:
            level = "Medium"
            suggestion = "Plan your studies and take short breaks."
        else:
            level = "High"
            suggestion = "Reduce workload and seek academic guidance."

        cursor.execute(
            "INSERT INTO stress_record(student_id, exam_id, stress_score, stress_level) VALUES (1,1,%s,%s)",
            (score, level)
        )
        db.commit()

        return render_template(
            "stress.html",
            level=level,
            suggestion=suggestion
        )

    return render_template("stress.html")

# RUN SERVER 
if __name__ == "__main__":
    app.run(debug=True)
