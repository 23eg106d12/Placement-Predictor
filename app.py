from flask import Flask, request, jsonify, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
with open("placement_model.pkl", "rb") as f:
    model = pickle.load(f)

@app.route("/")
def home():
    # loads templates/place.html
    return render_template("place.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Prepare features in the same order used in training
    input_data = [
        int(data["gender"]),
        float(data["ssc_p"]),
        int(data["ssc_b"]),
        float(data["hsc_p"]),
        int(data["hsc_b"]),
        int(data["hsc_s"]),
        int(data["degree_t"]),
        float(data["degree_p"]),
        int(data["workex"]),
        float(data["etest_p"]),
        int(data["specialisation"]),
        float(data["mba_p"])
    ]

    input_array = np.array(input_data).reshape(1, -1)

    # Predict salary
    predicted_salary = model.predict(input_array)[0]

    response = {
        "predicted_salary": round(float(predicted_salary), 2),
        "placement_status": "Likely Placed" if predicted_salary > 200000 else "Placement Uncertain"
    }
    return jsonify(response)

if __name__ == "__main__":
    app.run(debug=True)


# from flask import Flask, request, jsonify
# from flask_cors import CORS
# import xgboost as xgb
# import numpy as np

# app = Flask(__name__)
# CORS(app)

# import pickle

# with open("placement_model.pkl", "rb") as f:
#     model = pickle.load(f)

# @app.route("/predict", methods=["POST"])
# def predict():
#     data = request.get_json()

#     input_features = np.array([[
#         data["gender"] == "M",
#         data["ssc_p"],
#         data["ssc_b"] == "Central",
#         data["hsc_p"],
#         data["hsc_b"] == "Central",
#         1 if data["hsc_s"] == "Science" else 2 if data["hsc_s"] == "Commerce" else 3,
#         1 if data["degree_t"] == "Sci&Tech" else 2 if data["degree_t"] == "Comm&Mgmt" else 3,
#         data["degree_p"],
#         data["workex"] == "Yes",
#         data["etest_p"],
#         1 if data["specialisation"] == "Mkt&Fin" else 2,
#         data["mba_p"]
#     ]])

#     dm = xgb.DMatrix(input_features)
#     probability = float(model.predict(dm)[0]) * 100
#     salary = int(250000 + probability * 3000)

#     return jsonify({
#         "probability": round(probability, 2),
#         "status": "Likely to be Placed" if probability > 50 else "Placement Uncertain",
#         "expectedSalary": salary,
#         "confidence": "High" if probability > 75 else "Medium" if probability > 50 else "Low"
#     })

# if __name__ == "__main__":
#     app.run(debug=True)
