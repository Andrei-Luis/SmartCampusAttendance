import cv2
import face_recognition

person1Image = face_recognition.load_image_file("backend/recognition/TestFaces/AndreiLuis.jpg")
person1Encoding = face_recognition.face_encodings(person1Image)[0]

knownFaceEncodings = [person1Encoding]
knownFaceNames = ["Andrei Luis"]

matchIndex = matchFace(knownFaceEncodings, faceEncoding)

if matchIndex is not None:
    name = knownFaceNames[matchIndex]
else:
    name = "Unknown"