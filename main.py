from flask import Flask, render_template, request
import predictor
import os

app = Flask(__name__)

@app.route("/")
def hello_world():
    # render form template; prediction may be injected if available
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # gather input values from the form
    try:
        hours = float(request.form.get("hours", 0))
        attendance = float(request.form.get("attendance", 0))
        sleep = float(request.form.get("sleep", 0))
        previous = float(request.form.get("previous", 0))
    except ValueError:
        # invalid input; just rerender without prediction
        return render_template("index.html")

    # use the predictor module to compute the score
    score = predictor.predict_score(hours, attendance, sleep, previous)
    # pass the prediction back to the template for display
    return render_template("index.html", prediction=score)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)