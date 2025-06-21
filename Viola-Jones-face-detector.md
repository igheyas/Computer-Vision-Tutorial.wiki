![image](https://github.com/user-attachments/assets/5f36fb7c-f38e-4601-9249-dcf29c7abf2b)
![image](https://github.com/user-attachments/assets/ffabe4cd-bdca-40bc-b793-f9c69d94d9e8)
![image](https://github.com/user-attachments/assets/6d6c76f2-6ae2-4577-bafa-fad00ca8eca4)
```python
import cv2
import matplotlib.pyplot as plt

# Load image
img = cv2.imread('face.jpg')
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Load OpenCV’s pre-trained face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# Detect faces
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30),
    flags=cv2.CASCADE_SCALE_IMAGE
)

# Draw rectangles around detected faces
for (x, y, w, h) in faces:
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Show result
plt.figure(figsize=(8, 6))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("Viola–Jones Face Detection")
plt.axis("off")
plt.show()
```
![image](https://github.com/user-attachments/assets/c30bf2cf-8c07-47c2-a619-61aabfefda38)
![image](https://github.com/user-attachments/assets/c4fe4941-0184-46dd-95d3-164dceefd91b)
![image](https://github.com/user-attachments/assets/8135118f-a5c1-4f1f-b519-c3a349a48b6b)
![image](https://github.com/user-attachments/assets/832f9ea2-86bf-46c7-b255-0035bc48c29e)
![image](https://github.com/user-attachments/assets/68138bd2-6c9d-4ab1-b91e-a5f4aa9a88ac)
![image](https://github.com/user-attachments/assets/948312e4-f1ec-40c2-8ab4-d658f64c937b)
![image](https://github.com/user-attachments/assets/49fc3a2e-6114-482f-bfa3-042ac2206ee8)
![image](https://github.com/user-attachments/assets/1b1aa723-003a-4a11-8582-8a239cdc4266)
![image](https://github.com/user-attachments/assets/056a5e27-bd73-4554-8246-4d6c435c1cb2)
![image](https://github.com/user-attachments/assets/143f8240-c706-4a9f-8c0d-7b30e6e1aa55)
![image](https://github.com/user-attachments/assets/b0153b45-b9d0-4b80-8fed-e4abc1370779)
![image](https://github.com/user-attachments/assets/fa854415-d090-43a2-8f64-52b6e60860c6)

