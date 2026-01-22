from flask import Flask, render_template,request
import pickle

app=Flask(__name__)
model=pickle.load(open("D:\B Tech\TY\VAP_ML\Flask_App\home_price_flask_project\model\linear_model.pkl","rb"))

@app.route("/")

def home():
    return render_template("index.html")


@app.route("/predict",methods=["POST"])
def predict():
    area=float(request.form["area"])
    price=model.predict([[area]])
    return render_template("index.html",prediction=f"Estimated Price:₹ {price[0]:,.2f}")

if __name__ =="__main__":
    app.run(host="0.0.0.0",port=5000,debug=True)
