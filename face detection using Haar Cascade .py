import numpy as np
import cv2

face_classifier=cv2.CascadeClassifier(r"D:\Data Science With AI Practise PDF\open cv\Haarcascade\haarcascade_frontalface_default.xml")


image=cv2.imread(r"D:\Data Science With AI Practise PDF\open cv\WhatsApp Image 2025-09-21 at 11.57.59 AM.jpeg")


if image is None:
    print("Error: Image not found or cannot be loaded!")
    exit()
    
gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)


faces = face_classifier.detectMultiScale(gray,1.3,5)


if len(faces) == 0:
    print("No faces found!")
else:
    for(x,y,w,h) in faces: 
        cv2.rectangle(image,(x,y),(x+w, y+h), (127,0,255),2)
        
    cv2.imshow('Face Detection',image)
    cv2.waitKey(0)
    
    
cv2.destroyAllWindows()
        
                      