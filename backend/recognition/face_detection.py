import face_recognition
import cv2
from backend.recognition.face_matcher import matchFace
from backend.recognition.known_faces import(knownFaceEncodings, knownFaceNames)


def detectFaces(rgbFrame):
    faceLocations = face_recognition.face_locations(rgbFrame, model="hog")
    faceEncodings = face_recognition.face_encodings(rgbFrame, faceLocations)

    #print(len(faceEncodings))
    #if faceEncodings:
    #    print(faceEncodings[0])

    for faces in faceLocations:
        top, right, bottom, left = faces

        cv2.rectangle(rgbFrame, (left, top), (right, bottom), (0, 255, 0), 5)
            
    return rgbFrame