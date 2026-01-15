from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
import os
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# Load the trained model once
MODEL_PATH = os.path.join(os.getcwd(), 'oral_cancer_mobilenetv2_finetuned.h5')
model = load_model(MODEL_PATH)
IMG_SIZE = (224, 224)

def predict_image(img_path):
    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

    prediction = model.predict(img_array)[0][0]  # Probability of class 1 (normal)
    
    if prediction < 0.5:
        confidence = (1 - prediction) * 100
        result = f"Cancer Detected ({confidence:.2f}% confidence)"
    else:
        confidence = prediction * 100
        result = f"Normal Tissue ({confidence:.2f}% confidence)"
    
    return result, confidence

def index(request):
    result = None
    confidence = None
    image_url = None

    if request.method == 'POST' and request.FILES.get('image'):
        image_file = request.FILES['image']
        fs = FileSystemStorage()
        filename = fs.save(image_file.name, image_file)
        image_url = fs.url(filename)
        image_path = os.path.join('media', filename)

        result, confidence = predict_image(image_path)

    return render(request, 'index.html', {
        'result': result,
        'confidence': confidence,
        'image_url': image_url,
    })
