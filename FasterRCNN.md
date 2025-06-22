![image](https://github.com/user-attachments/assets/51b89472-8cd8-44b9-82dc-6659dba5fbce)
![image](https://github.com/user-attachments/assets/f7f1f20e-d615-4f95-a392-5a4f2f0286c2)
![image](https://github.com/user-attachments/assets/9701f26b-3fe5-4fe3-8ec8-8d20807708c3)
![image](https://github.com/user-attachments/assets/5d9ba642-7969-4383-8243-31834d41f431)
```python
# 2) Faster R-CNN object detection & drawing code

import torch
from torchvision import models, transforms
import cv2
import matplotlib.pyplot as plt
import numpy as np
import os

# COCO category names (0 is background)
COCO_INSTANCE_CATEGORY_NAMES = [
    '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
    'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass',
    'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet',
    'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave',
    'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
    'scissors', 'teddy bear', 'hair dryer', 'toothbrush'
]

# 1) Load the pre-trained Faster R-CNN model
model = models.detection.fasterrcnn_resnet50_fpn(pretrained=True)
model.eval()  # set to evaluation mode

# 2) Read & prepare the image
image_path = "frame2.png"  # ← replace with your file
if not os.path.isfile(image_path):
    raise FileNotFoundError(f"Cannot find {image_path}")

# Load with OpenCV, convert BGR→RGB
img_bgr = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

# Transform to tensor [0,1] and add batch dim
transform = transforms.Compose([
    transforms.ToTensor(),  # scales to [0,1] and converts to float32
])
img_tensor = transform(img_rgb)  # shape [3, H, W]
input_tensor = img_tensor.unsqueeze(0)  # shape [1, 3, H, W]

# 3) Run inference
with torch.no_grad():
    outputs = model(input_tensor)[0]

# 4) Parse outputs
boxes  = outputs['boxes'].cpu().numpy()   # [N,4] in (xmin,ymin,xmax,ymax)
scores = outputs['scores'].cpu().numpy()  # [N]
labels = outputs['labels'].cpu().numpy()  # [N] integer IDs

# 5) Draw boxes & class names
threshold = 0.5  # confidence threshold
box_color  = (255, 0, 0)  # blue in BGR
text_color = (255, 0, 0)

for box, score, lbl in zip(boxes, scores, labels):
    if score < threshold:
        continue
    xmin, ymin, xmax, ymax = box.astype(int)
    class_name = COCO_INSTANCE_CATEGORY_NAMES[lbl]
    # Draw rectangle
    cv2.rectangle(img_bgr,
                  (xmin, ymin),
                  (xmax, ymax),
                  box_color, 2)
    # Draw label
    cv2.putText(img_bgr,
                f"{class_name}: {score:.2f}",
                (xmin, ymin - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, text_color, 2)

# 6) Display with matplotlib
img_out = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(10, 8))
plt.imshow(img_out)
plt.axis('off')
plt.title("Faster R-CNN Object Detection (blue boxes, class names)")
plt.show()
```
![image](https://github.com/user-attachments/assets/4316bcd9-3721-43ab-b862-30a87b9631c2)

![image](https://github.com/user-attachments/assets/c0139078-3a71-4b35-a3ee-71ee1fe87092)
![image](https://github.com/user-attachments/assets/a076c78a-a56d-4131-bf50-80089ff9c3b9)

![image](https://github.com/user-attachments/assets/d2c96553-ef70-4632-ad3e-8b2eb727f375)
![image](https://github.com/user-attachments/assets/f33074de-5ba6-44e9-a2b0-d9f33957e145)
![image](https://github.com/user-attachments/assets/28f23035-1eb4-4f7b-909a-7fe9fcfdf41c)
![image](https://github.com/user-attachments/assets/7b7a32d4-0e50-4abd-9f04-f2e22dd50a5d)
![image](https://github.com/user-attachments/assets/3078a5e5-cc09-4585-8e6c-a55054c19826)
![image](https://github.com/user-attachments/assets/e0954db3-dc30-4817-ad5a-81360527c7d6)
![image](https://github.com/user-attachments/assets/c54ac40a-b992-4cd2-a121-745e6d9a5330)
![image](https://github.com/user-attachments/assets/6f0df7f4-462d-4e6e-8c70-1c7759534718)
![image](https://github.com/user-attachments/assets/f9bfa82f-5ca6-4f3d-aea0-37f3607f0653)
