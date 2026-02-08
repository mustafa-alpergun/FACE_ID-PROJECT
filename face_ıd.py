import cv2
import os
import numpy as np

# Yüz tanıyıcı ve dedektör
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

DATA_FILE = "yuz_modeli.yml"
cap = cv2.VideoCapture(0)

if not os.path.exists(DATA_FILE):
    print("Yüz kaydı yok. Kaydetmek için 's' tuşuna basın.")
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
        cv2.imshow("Kayit Modu", frame)
        if cv2.waitKey(1) & 0xFF == ord('s') and len(faces) > 0:
            # Yüzü eğit ve kaydet
            (x, y, w, h) = faces[0]
            face_roi = gray[y:y+h, x:x+w]
            recognizer.train([face_roi], np.array([1]))
            recognizer.save(DATA_FILE)
            print("Yüz başarıyla kaydedildi!")
            break
else:
    recognizer.read(DATA_FILE)
    print("Yüz tanıma başlıyor...")
    
    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face_roi = gray[y:y+h, x:x+w]
            label, confidence = recognizer.predict(face_roi)

            # Confidence (Güven) değeri ne kadar düşükse eşleşme o kadar iyidir
            if confidence < 70:
                text = "KILIT ACILDI"
                color = (0, 255, 0) # Yeşil
            else:
                text = "KILITLI"
                color = (0, 0, 255) # Kırmızı

            cv2.putText(frame, f"{text} ({int(confidence)})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

        cv2.imshow("Face ID", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()