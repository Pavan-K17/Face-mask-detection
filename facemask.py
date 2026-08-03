import os
import cv2
import numpy as np
import datetime

from tensorflow.keras import Input
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

MODEL_PATH = "mymodel.keras"

# =====================================================
# TRAIN MODEL
# =====================================================

if not os.path.exists(MODEL_PATH):

    print("Training model...")

    model = Sequential([
        Input(shape=(150, 150, 3)),

        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(),

        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(),

        Conv2D(32, (3, 3), activation="relu"),
        MaxPooling2D(),

        Flatten(),

        Dense(100, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True
    )

    test_datagen = ImageDataGenerator(
        rescale=1.0 / 255
    )

    training_set = train_datagen.flow_from_directory(
        "train",
        target_size=(150, 150),
        batch_size=16,
        class_mode="binary"
    )

    test_set = test_datagen.flow_from_directory(
        "test",
        target_size=(150, 150),
        batch_size=16,
        class_mode="binary"
    )

    print("Class Mapping:", training_set.class_indices)

    model.fit(
        training_set,
        epochs=10,
        validation_data=test_set
    )

    model.save(MODEL_PATH)

    print("Model saved successfully!")

# =====================================================
# LOAD MODEL
# =====================================================

print("Loading model...")
mymodel = load_model(MODEL_PATH)

# =====================================================
# FACE DETECTOR
# =====================================================

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise Exception("Failed to load Haar Cascade")

# =====================================================
# WEBCAM
# =====================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise Exception("Could not open webcam")

print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    for (x, y, w, h) in faces:

        face_img = frame[y:y+h, x:x+w]

        face_img = cv2.resize(face_img, (150, 150))

        # IMPORTANT
        face_img = face_img.astype("float32") / 255.0

        face_img = np.expand_dims(face_img, axis=0)

        pred = mymodel.predict(
            face_img,
            verbose=0
        )[0][0]

        confidence = round(float(pred) * 100, 2)

        # Most datasets:
        # with_mask = 0
        # without_mask = 1

        if pred > 0.5:

            label = f"NO MASK {confidence:.1f}%"
            color = (0, 0, 255)

        else:

            label = f"MASK {(100-confidence):.1f}%"
            color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            color,
            2
        )

        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

    current_time = datetime.datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    cv2.putText(
        frame,
        current_time,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Face Mask Detection",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()