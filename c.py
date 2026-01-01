import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import math
import os
from tensorflow.keras.models import load_model

# Load your custom trained model
model = load_model("best_mobilenetv2.h5")

# Load labels automatically from labels.txt
with open("labels.txt", "r") as f:
    labels = [line.strip() for line in f]

cap = cv2.VideoCapture(0)
detector = HandDetector(maxHands=1)

offset = 20
imgSize = 300  

while True:
    success, img = cap.read()
    if not success:
        break

    imgOutput = img.copy()
    hands, img = detector.findHands(img)

    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgH, imgW, _ = img.shape

        # Safe crop (clamp to image boundaries)
        x1 = max(0, x - offset)
        y1 = max(0, y - offset)
        x2 = min(imgW, x + w + offset)
        y2 = min(imgH, y + h + offset)

        imgCrop = img[y1:y2, x1:x2]

        if imgCrop.size != 0:  # only process valid crops
            aspectRatio = h / w

            if aspectRatio > 1:
                k = imgSize / h
                wCal = math.ceil(k * w)
                imgResize = cv2.resize(imgCrop, (wCal, imgSize))
                wGap = math.ceil((imgSize - wCal) / 2)
                imgWhite[:, wGap:wCal + wGap] = imgResize
            else:
                k = imgSize / w
                hCal = math.ceil(k * h)
                imgResize = cv2.resize(imgCrop, (imgSize, hCal))
                hGap = math.ceil((imgSize - hCal) / 2)
                imgWhite[hGap:hCal + hGap, :] = imgResize

            # Preprocess for model (resize to 128x128, normalize)
            imgInput = cv2.resize(imgWhite, (128, 128))
            imgInput = imgInput.astype("float32") / 255.0
            imgInput = np.expand_dims(imgInput, axis=0)  # shape (1,128,128,3)

            # Predict
            prediction = model.predict(imgInput)
            index = np.argmax(prediction)
            label = labels[index]

            print(f"Prediction: {label} | Confidence: {prediction[0][index]:.2f}")

            # Draw bounding box + label
            cv2.rectangle(imgOutput, (x - offset, y - offset - 50),
                          (x - offset + 120, y - offset), (255, 0, 255), cv2.FILLED)
            cv2.putText(imgOutput, label, (x, y - 26),
                        cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
            cv2.rectangle(imgOutput, (x - offset, y - offset),
                          (x + w + offset, y + h + offset), (255, 0, 255), 4)

            cv2.imshow("ImageCrop", imgCrop)
            cv2.imshow("ImageWhite", imgWhite)

    cv2.imshow("Image", imgOutput)

    key = cv2.waitKey(1)
    if key == ord("q"):  # quit
        break

cap.release()
cv2.destroyAllWindows()
