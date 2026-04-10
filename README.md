# Face Recognition Attendance System

A real-time attendance management system that uses facial recognition technology to automatically detect and log attendance via webcam. Built with Python, OpenCV, and the face_recognition library.

--- 

### Features

1. Real-time face detection via webcam
2. Automatic attendance logging with timestamp
3. Prevents duplicate entries in the same session
4. Graceful fallback to Haar Cascade if face_recognition is unavailable
5. Supports JPG, JPEG, and PNG training images
6. Press Q to close the window

---

### How It Works

- Load Training Images — reads all images from Training_images/, extracts names from filenames
- Generate Face Encodings — converts each face into a 128-dimensional vector using a deep neural network
- Start Webcam Loop — captures frames in real time
Detect & Match — detects faces in each frame, computes distance to known encodings
- Mark Attendance — writes Name, Time to Attendance.csv (once per session per person)
- Display Output — draws a green bounding box and name label on the webcam feed

---


### Future Improvements

 - Web-based dashboard to view attendance records
 - Email/SMS notifications on attendance
 - Support for multiple cameras
 - Export attendance as PDF or Excel report
 - GUI using Tkinter or PyQt