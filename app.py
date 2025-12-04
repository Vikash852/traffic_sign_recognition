from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import cv2
import numpy as np

app = Flask(__name__)

model = load_model("traffic_sign_model.h5")

classes = [
    'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60',
    'Speed limit 70', 'Speed limit 80', 'End speed 80', 'Speed limit 100',
    'Speed limit 120', 'No passing', 'No passing heavy vehicles',
    'Right of way', 'Priority road', 'Yield', 'Stop', 'No vehicles',
    'No heavy vehicles', 'No entry', 'General caution', 'Dangerous left curve',
    'Dangerous right curve', 'Double curve', 'Bumpy road', 'Slippery road',
    'Road narrows right', 'Road work', 'Traffic light', 'Pedestrian',
    'Children crossing', 'Bicycle crossing', 'Snow danger', 'Animals crossing',
    'End of all speed limits', 'Turn right ahead', 'Turn left ahead',
    'Ahead only', 'Go straight or right', 'Go straight or left',
    'Keep right', 'Keep left', 'Roundabout', 'End no passing',
    'End no passing for heavy vehicles'
]

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['image']
    file.save("uploaded.jpg")

    img = cv2.imread("uploaded.jpg")
    img = cv2.resize(img, (32, 32))
    img = img / 255.0

    pred = model.predict(img.reshape(1, 32, 32, 3))
    pred_class = np.argmax(pred)
    result = classes[pred_class]

    return render_template('index.html', prediction=result)

if __name__ == "__main__":
    app.run(debug=True)