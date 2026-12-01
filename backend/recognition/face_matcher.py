import face_recognition
import numpy as np

def matchFace(knownFaceEncodings, faceEncoding, tolerance=0.6):
    if len(knownFaceEncodings) == 0:
        return None

    faceDistance = face_recognition.face_distance(knownFaceEncodings, faceEncoding)

    bestMatchIndex = np.argmin(faceDistance)

    if  faceDistance[bestMatchIndex] <= tolerance:
        return bestMatchIndex
