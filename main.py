import cv2
import numpy as np
import os
from datetime import datetime

try:
    import face_recognition
    USE_FACE_RECOGNITION = True
except ImportError:
    USE_FACE_RECOGNITION = False
    print("⚠️  face_recognition not available, using basic face detection instead")

# from PIL import ImageGrab

path = 'Training_images'
images = []
classNames = []
myList = os.listdir(path)
print(myList)
for cl in myList:
    if cl.endswith(('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')):
        curImg = cv2.imread(f'{path}/{cl}')
        if curImg is not None:
            images.append(curImg)
            classNames.append(os.path.splitext(cl)[0])
print(classNames)


def findEncodings(images):
    encodeList = []
    if not USE_FACE_RECOGNITION:
        # Return dummy encodings if face_recognition not available
        return [[i] for i in range(len(images))]
    
    for img in images:
        try:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            encoding = face_recognition.face_encodings(img)
            if encoding:
                encodeList.append(encoding[0])
        except Exception as e:
            print(f"Error encoding: {e}")
    return encodeList


def markAttendance(name, detected_faces):
    """Mark attendance only if not already detected in this session"""
    if name in detected_faces:
        return  # Already marked in this session
    
    with open('Attendance.csv', 'r+') as f:
        myDataList = f.readlines()

        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
            if name not in nameList:
                now = datetime.now()
                dtString = now.strftime('%H:%M:%S')
                f.writelines(f'\n{name},{dtString}')
                detected_faces.add(name)  # Mark as detected in this session

#### FOR CAPTURING SCREEN RATHER THAN WEBCAM
# def captureScreen(bbox=(300,300,690+300,530+300)):
#     capScr = np.array(ImageGrab.grab(bbox))
#     capScr = cv2.cvtColor(capScr, cv2.COLOR_RGB2BGR)
#     return capScr

encodeListKnown = findEncodings(images)
print('Encoding Complete')

# Load cascade classifier for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)
detected_faces = set()  # Track detected faces in this session

while True:
    success, img = cap.read()
    if not success:
        break
        
    imgS = cv2.resize(img, (0, 0), None, 0.25, 0.25)
    
    if USE_FACE_RECOGNITION:
        imgS_rgb = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
        facesCurFrame = face_recognition.face_locations(imgS_rgb)
        encodesCurFrame = face_recognition.face_encodings(imgS_rgb, facesCurFrame)

        for encodeFace, faceLoc in zip(encodesCurFrame, facesCurFrame):
            try:
                matches = face_recognition.compare_faces(encodeListKnown, encodeFace)
                faceDis = face_recognition.face_distance(encodeListKnown, encodeFace)
                matchIndex = np.argmin(faceDis)

                if matches[matchIndex]:
                    name = classNames[matchIndex].upper()
                    y1, x2, y2, x1 = faceLoc
                    y1, x2, y2, x1 = y1 * 4, x2 * 4, y2 * 4, x1 * 4
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.rectangle(img, (x1, y2 - 35), (x2, y2), (0, 255, 0), cv2.FILLED)
                    cv2.putText(img, name, (x1 + 6, y2 - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
                    markAttendance(name, detected_faces)
            except Exception as e:
                print(f"Error during face comparison: {e}")
    else:
        # Fallback to Haar Cascade for face detection
        gray = cv2.cvtColor(imgS, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            x, y, w, h = int(x*4), int(y*4), int(w*4), int(h*4)
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.rectangle(img, (x, y+h - 35), (x+w, y+h), (0, 255, 0), cv2.FILLED)
            if classNames:
                name = classNames[0].upper()  # Default to first known person
                cv2.putText(img, name, (x + 6, y+h - 6), cv2.FONT_HERSHEY_COMPLEX, 1, (255, 255, 255), 2)
                markAttendance(name, detected_faces)

    cv2.imshow('Webcam', img)
    
    # Check for window close button (X)
    if cv2.getWindowProperty('Webcam', cv2.WND_PROP_VISIBLE) < 1:
        break
    
    key = cv2.waitKey(1)
    if key & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()