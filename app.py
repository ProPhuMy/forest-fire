import pickle, bz2
from flask import Flask, request, render_template
import numpy as np
import pandas as pd
from app_logger import log
import warnings
import os
from flask import send_file
warnings.filterwarnings("ignore")


app = Flask(__name__)
# Đường dẫn file CSV
CSV_FILE = "history.csv"

# Tạo file CSV nếu chưa có
if not os.path.exists(CSV_FILE):
    df = pd.DataFrame(columns=["Temperature", "Wind_Speed", "FFMC", "DMC", "ISI","FWI", "Prediction"])
    df.to_csv(CSV_FILE, index=False)

# Import Classification and Regression model file
C_pickle = bz2.BZ2File('Model/classification_model.pkl', 'rb')
R_pickle = bz2.BZ2File('Model/regression_model.pkl', 'rb')
model_C = pickle.load(C_pickle)
model_R = pickle.load(R_pickle)



# Route for homepage
@app.route('/')
def home():
    log.info('Home page loaded successfully')
    return render_template('index.html')



# Route for Classification Model

@app.route('/predictC', methods=['POST', 'GET'])
def predictC():
    if request.method == 'POST':
        try:
            #  reading the inputs given by the user
            Temperature=float(request.form['Temperature'])
            Wind_Speed =float(request.form['Ws'])
            FFMC=float(request.form['FFMC'])
            DMC=float(request.form['DMC'])
            ISI=float(request.form['ISI'])

            features = [Temperature, Wind_Speed,FFMC, DMC, ISI]

            Float_features = [float(x) for x in features]
            final_features = [np.array(Float_features)]
            print("Final features are :", final_features)
            prediction = model_C.predict(final_features)[0]
            FWI = model_R.predict(final_features)[0]
            print("Prediction Regression is :", model_R.predict(final_features))
            # print("FWI is :", FWI)
            print("Prediction Classification is :", model_C.predict(final_features))
            new_data = pd.DataFrame([{
            "Temperature": Temperature,
            "Wind_Speed": Wind_Speed,
            "FFMC": FFMC,
            "DMC": DMC,
            "ISI": ISI,
            "FWI": FWI,
            "Prediction": prediction
        }])
            new_data.to_csv(CSV_FILE, mode='a', header=False, index=False)
            log.info('Prediction done for Classification model')
            print("Prediction is :", prediction)
            if prediction == "not fire":
                text = 'Forest safe'
            else:
                text = 'Warning: Forest fire detected'
            return render_template('index.html', prediction_text1="{} --- FWI index:{}".format(text, FWI))
        except Exception as e:
            log.error('Input error, check input', e)
        return render_template('index.html', prediction_text1="Kiểm tra thông số đầu vào!!!")
                    
@app.route('/dashboard')
def dashboard():
    if os.path.exists(CSV_FILE) and os.path.getsize(CSV_FILE) > 0:
        df = pd.read_csv(CSV_FILE)
        history = df.to_dict(orient="records")
    else:
        history = []  # Nếu chưa có dữ liệu thì trả về rỗng

    return render_template('dashboard.html', history=history)
@app.route('/download')
def download():
    return send_file(CSV_FILE, as_attachment=True)
# Run APP in Debug mode

if __name__ == "__main__":
    app.run(debug=True, port= 5000)
