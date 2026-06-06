import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras import models

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image


# Load Dataset
dataset = tf.keras.preprocessing.image_dataset_from_directory(
    "PlantVillage",
    image_size = (128,128),
    batch_size = 32,
    validation_split = 0.2,
    subset = "both",
    seed = 42
)
train_ds , val_ds = dataset
print (train_ds.class_names)

# Improve Performance (training becomes faster)
AUTOTUNE = tf.data.AUTOTUNE  
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# creating CNN models
model = models.Sequential([
    layers.Rescaling(1./255),

    layers.Conv2D(32,(3,3),activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(64,(3,3),activation='relu'),
    layers.MaxPooling2D(),

    layers.Conv2D(128,(3,3),activation='relu'),
    layers.MaxPooling2D(),
     
    layers.Flatten(),
    layers.Dense(128, activation= 'relu'),
    layers.Dense(3, activation= 'softmax')
])

# Compile model
model.compile(
    optimizer= 'adam',
    loss = 'sparse_categorical_crossentropy',
    metrics = ['accuracy']
)

# Train model
history = model.fit(
    train_ds,
    validation_data= val_ds,
    epochs = 10
)

# Evaluate
loss , accuracy = model.evaluate(val_ds)
print("Accuracy:", accuracy)

# Save model 
model.save("plant_disease_model.keras")

# Prediction of new image
model = load_model("plant_disease_model.keras")
# image loading
img = image.load_img(
    "PlantVillage/Potato___healthy/1ae826e2-5148-47bd-a44c-711ec9cc9c75___RS_HL 1954.JPG",
    target_size = (128,128)
)
# converting into array
img_array = image.img_to_array(img)
img_array = np.expand_dims(
    img_array,
    axis= 0
)

# prediction
prediction = model.predict(img_array)

# Convert prediction into class_names
class_names = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]
predicted_class = class_names[
    np.argmax(prediction)
]

print("Prediction:", predicted_class)