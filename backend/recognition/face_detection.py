import face_recognition
import cv2

def detectFaces(rgbFrame):
    faceLocations = face_recognition.face_locations(rgbFrame, model="hog")
    
    for faces in faceLocations:
        top, right, bottom, left = faces

        cv2.rectangle(rgbFrame, (left, top), (right, bottom), (0, 255, 0), 5)
            
    return rgbFrame