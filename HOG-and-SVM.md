![image](https://github.com/user-attachments/assets/0ce23a0b-35e8-4bac-af33-66624ced8c14)
![image](https://github.com/user-attachments/assets/47361a4f-2afd-4827-b115-58b354935402)
```python
import cv2
import matplotlib.pyplot as plt

# Load the image
img = cv2.imread("people.jpg")
img = cv2.resize(img, (640, 480))  # Resize for better results

# Initialize HOG descriptor + default SVM for people
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Detect people in the image
(rects, weights) = hog.detectMultiScale(
    img, 
    winStride=(8, 8),
    padding=(8, 8),
    scale=1.05
)

# Draw bounding boxes
for (x, y, w, h) in rects:
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Show result using matplotlib
plt.figure(figsize=(10, 6))
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title("HOG + SVM Human Detection")
plt.axis("off")
plt.show()
```
![image](https://github.com/user-attachments/assets/a2b8fa24-6970-4609-9e10-67ee1576a847)

![image](https://github.com/user-attachments/assets/0c7e5592-e57d-44b1-93ce-3732a546ba1e)

![image](https://github.com/user-attachments/assets/c95d503f-0fcd-40d7-a9f1-edd840b8102f)

![image](https://github.com/user-attachments/assets/1cbde6c6-a6f3-479d-887b-3517ef2b398c)
![image](https://github.com/user-attachments/assets/410e3d9a-df96-4bde-b741-8c8e659f5d5d)
![image](https://github.com/user-attachments/assets/7be3099b-32b9-44c1-896b-d9001faddbef)

![image](https://github.com/user-attachments/assets/8614a285-9416-4dc2-bd0d-796b16216dbe)
![image](https://github.com/user-attachments/assets/24cda049-2246-45b0-967f-01a3bfea44db)
![image](https://github.com/user-attachments/assets/fa93ddd2-e4a0-4e18-ad6c-877017f248ad)
![image](https://github.com/user-attachments/assets/ad4fb057-4919-4765-bfbe-0943d21e62c1)
