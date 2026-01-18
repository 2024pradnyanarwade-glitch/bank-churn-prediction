from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load the model you created in Colab
model = joblib.load('churn_model.pkl')

@app.route('/')
def home():
    # This tells Python to show the HTML file when you open the link
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json # Get numbers from the website
    
    # We create a list of all 19 features the model needs. 
    # We use your inputs and fill the rest with averages (like we did in Colab)
    features = [
        46, 1, 2, 3, 1, 2, 0, 35, 
        int(data['rel_count']), 2, int(data['contacts']), 
        8000, float(data['revolving']), 7000, 0.7, 
        float(data['total_amt']), int(data['trans_ct']), 0.7, 0.2
    ]
    
    prediction = model.predict([features])[0]
    
    # Send the result back to the website
    status = "Stay" if prediction == 1 else "Exit"
    return jsonify({'result': status})

if __name__ == '__main__':
    app.run(debug=True)