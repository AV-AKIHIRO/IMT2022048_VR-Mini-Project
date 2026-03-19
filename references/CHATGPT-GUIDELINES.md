I will strictly follow the structure you requested and the project specification in your uploaded PDF. The instructions below align exactly with the tasks, constraints, architectures, and evaluation metrics described in the project document. 

---

# PHASE 0: Dataset Exploration & Top-5 Category Selection

## BEFORE THIS PHASE

Dataset state:

```
dataset/
 ├── image/
 │    ├── 000001.jpg
 │    ├── 000002.jpg
 │    └── ...
 └── annotation/
      ├── 000001.json
      ├── 000002.json
      └── ...
```

Each JSON contains:

```
{
 "source": "shop",
 "pair_id": 123,
 "item1": {
   "category_id": 2,
   "category_name": "long sleeve top",
   "bounding_box": [x1,y1,x2,y2],
   "segmentation": [[x1,y1,...]],
   ...
 }
}
```

Important categories (from spec):

| id | category             |
| -- | -------------------- |
| 1  | short sleeve top     |
| 2  | long sleeve top      |
| 3  | short sleeve outwear |
| 4  | long sleeve outwear  |
| 5  | vest                 |
| 6  | sling                |
| 7  | shorts               |
| 8  | trousers             |
| 9  | skirt                |
| 10 | short sleeve dress   |
| 11 | long sleeve dress    |
| 12 | vest dress           |
| 13 | sling dress          |

Evaluation **must use only top-5 most frequent categories**. 

---

# STEP 0.1 — Install Required Packages

Run in **Colab / Kaggle GPU**.

```python
!pip install tqdm shapely pycocotools ultralytics detectron2 -q
```

---

# STEP 0.2 — Count Category Frequencies

Create a script to scan **all JSON annotations**.

```python
import os
import json
from collections import Counter
from tqdm import tqdm

ANNOT_DIR = "/content/data/annotation"

category_counter = Counter()
category_name_map = {}

for file in tqdm(os.listdir(ANNOT_DIR)):
    if not file.endswith(".json"):
        continue
        
    with open(os.path.join(ANNOT_DIR, file)) as f:
        data = json.load(f)
        
    for key in data.keys():
        if key.startswith("item"):
            item = data[key]
            cid = item["category_id"]
            cname = item["category_name"]
            
            category_counter[cid] += 1
            category_name_map[cid] = cname

print(category_counter)
```

---

# STEP 0.3 — Identify Top-5 Categories

```python
top5 = category_counter.most_common(5)

top5_ids = [c[0] for c in top5]

top5_names = [category_name_map[c] for c in top5_ids]

print("Top 5 Category IDs:", top5_ids)
print("Top 5 Names:", top5_names)
```

Example output (example only):

```
Top 5 IDs: [1,2,8,9,7]

Top 5 Names:
short sleeve top
long sleeve top
trousers
skirt
shorts
```

---

# STEP 0.4 — Save Top-5 Categories

```python
import json

top5_info = {
    "ids": top5_ids,
    "names": top5_names
}

with open("top5_categories.json","w") as f:
    json.dump(top5_info,f,indent=4)
```

---

# AFTER THIS PHASE

Dataset unchanged, but we now know:

```
Top5 categories = [C1,C2,C3,C4,C5]
```

All further training will **ignore other categories**.

---

# POTENTIAL PITFALLS

### Problem: Some images contain no top-5 classes

Fix:

Skip them.

### Problem: Images contain both top-5 and non-top5

Fix:

Keep only top-5 items.

---

# PHASE 1: Data Preprocessing & Custom Dataset Creation

---

# BEFORE THIS PHASE

You have:

```
images/
annotations/
top5_categories.json
```

No dataset splits.

No processed labels.

---

# STEP 1.1 — JSON Parsing Logic

We need:

```
image_path
category_id
bounding_box
segmentation
```

Create **unified parser**.

```python
def parse_annotation(json_path, top5_ids):
    
    with open(json_path) as f:
        data = json.load(f)
        
    items = []
    
    for key in data.keys():
        if key.startswith("item"):
            
            item = data[key]
            
            cid = item["category_id"]
            
            if cid not in top5_ids:
                continue
            
            bbox = item["bounding_box"]
            segmentation = item["segmentation"]
            
            items.append({
                "category_id": cid,
                "bbox": bbox,
                "segmentation": segmentation
            })
    
    return items
```

---

# STEP 1.2 — Label Mapping

We need mapping:

```
original category id → new index
```

Example:

```
[1,2,8,9,7] → [0,1,2,3,4]
```

Code:

```python
import json

with open("top5_categories.json") as f:
    top5 = json.load(f)

top5_ids = top5["ids"]

label_map = {cid:i for i,cid in enumerate(top5_ids)}

reverse_map = {v:k for k,v in label_map.items()}
```

Save:

```python
json.dump(label_map,open("label_map.json","w"))
```

---

# STEP 1.3 — Multi-Label Classification Labels

Each image → vector of size 5.

Example:

```
Image contains: trousers + shirt

label = [1,1,0,0,0]
```

Code:

```python
import numpy as np

def create_multilabel(items, label_map):

    label = np.zeros(len(label_map))

    for item in items:
        idx = label_map[item["category_id"]]
        label[idx] = 1
        
    return label
```

---

# STEP 1.4 — Convert Segmentation Polygons → Masks

Needed for **Mask R-CNN and U-Net**.

```python
import numpy as np
import cv2

def polygons_to_mask(polygons, height, width):

    mask = np.zeros((height,width),dtype=np.uint8)
    
    for poly in polygons:
        
        pts = np.array(poly).reshape(-1,2).astype(np.int32)
        
        cv2.fillPoly(mask,[pts],1)
        
    return mask
```

---

# STEP 1.5 — Convert BBox Format

Dataset:

```
[x1,y1,x2,y2]
```

YOLO needs:

```
cx,cy,w,h
```

```python
def bbox_to_yolo(bbox,w,h):

    x1,y1,x2,y2 = bbox
    
    cx = (x1+x2)/2/w
    cy = (y1+y2)/2/h
    bw = (x2-x1)/w
    bh = (y2-y1)/h
    
    return [cx,cy,bw,bh]
```

---

# STEP 1.6 — Handle Class Imbalance

Recommended:

### Method 1 — Class Weights (BEST)

```python
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weights = compute_class_weight(
    'balanced',
    classes=np.arange(5),
    y=all_labels
)
```

Use in loss.

---

### Method 2 — Weighted Sampler

```python
from torch.utils.data import WeightedRandomSampler
```

---

### Method 3 — Data Augmentation

```
horizontal flip
random crop
color jitter
```

---

# STEP 1.7 — Train / Val / Test Split

Recommended:

```
Train = 70%
Val = 15%
Test = 15%
```

Code:

```python
from sklearn.model_selection import train_test_split
import os

images = sorted(os.listdir("images"))

train,valtest = train_test_split(images,test_size=0.3,random_state=42)

val,test = train_test_split(valtest,test_size=0.5)
```

---

# STEP 1.8 — Save Splits

```
splits/
   train.txt
   val.txt
   test.txt
```

---

# STEP 1.9 — Final Folder Structure

AFTER preprocessing:

```
project/

images/
annotations/

splits/
   train.txt
   val.txt
   test.txt

processed/
   label_map.json
   top5_categories.json

yolo_dataset/
   images/train
   images/val
   labels/train
   labels/val

coco_annotations/
   train.json
   val.json
```

---

# POTENTIAL PITFALLS

### 1 Polygon format errors

Fix:

```
reshape(-1,2)
```

---

### 2 Memory issues

Use:

```
image size 640
batch size 8
```

---

# PHASE 2: Multi-Label Classification Task

(Project Section 3.1 & 4.1) 

---

# BEFORE THIS PHASE

You have:

```
train.txt
val.txt
test.txt
label_map.json
```

---

# STEP 2.1 — Choose Backbone

Best choice:

### EfficientNet-B0

Reason:

| Model          | Params | Accuracy | Speed   |
| -------------- | ------ | -------- | ------- |
| ResNet50       | 25M    | good     | medium  |
| EfficientNetB0 | **5M** | good     | fast    |
| MobileNetV3    | 3M     | lower    | fastest |

Recommended:

```
EfficientNet-B0
```

---

# STEP 2.2 — Dataset Class

```python
import torch
from torch.utils.data import Dataset
import cv2
import numpy as np

class FashionDataset(Dataset):

    def __init__(self,image_list,transform=None):

        self.images=image_list
        self.transform=transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self,idx):

        img_path=self.images[idx]
        ann_path=img_path.replace("image","annotation").replace(".jpg",".json")

        img=cv2.imread(img_path)
        img=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)

        items=parse_annotation(ann_path,top5_ids)

        label=create_multilabel(items,label_map)

        if self.transform:
            img=self.transform(img)

        return img,torch.tensor(label).float()
```

---

# STEP 2.3 — Model

```python
import torchvision.models as models
import torch.nn as nn

model=models.efficientnet_b0(pretrained=True)

model.classifier[1]=nn.Linear(1280,5)
```

Sigmoid handled by loss.

---

# STEP 2.4 — Loss

```python
criterion=nn.BCEWithLogitsLoss()
```

---

# STEP 2.5 — Training Loop

```python
for epoch in range(EPOCHS):

    model.train()

    for imgs,labels in train_loader:

        optimizer.zero_grad()

        out=model(imgs)

        loss=criterion(out,labels)

        loss.backward()

        optimizer.step()
```

---

# STEP 2.6 — Evaluation Metrics

Required metrics: 

```
Precision
Recall
F1
Macro F1
Micro F1
ROC-AUC
```

Code:

```python
from sklearn.metrics import classification_report,roc_auc_score

preds=torch.sigmoid(outputs).cpu().numpy()

preds=(preds>0.5).astype(int)

print(classification_report(gt,preds))
```

ROC:

```python
roc_auc_score(gt,preds,average=None)
```

---

# AFTER THIS PHASE

You have trained classification model:

```
classification_model.pt
```

---

# PHASE 3: Detection + Instance Segmentation

(Project Section 3.2) 

You **must train ALL 3 models**

```
YOLO
MaskRCNN
U-Net
```

---

# 3.1 YOLOv8-Seg

Library:

```
ultralytics
```

---

### Dataset format

```
yolo_dataset/
  images/train
  images/val
  labels/train
```

Label format:

```
class cx cy w h
```

---

### Train

```python
from ultralytics import YOLO

model=YOLO("yolov8n-seg.pt")

model.train(
    data="dataset.yaml",
    epochs=50,
    imgsz=640,
    batch=8
)
```

---

### From Scratch

```
YOLO("yolov8n-seg.yaml")
```

---

### Evaluation

```
model.val()
```

Metrics:

```
mAP@0.5
mAP@0.5:0.95
```

---

# 3.2 Mask R-CNN

Library:

```
torchvision
```

---

### Model

```python
import torchvision
model=torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True)

num_classes=6

model.roi_heads.box_predictor.cls_score=nn.Linear(1024,num_classes)
```

---

### Dataset format

COCO format.

---

### Training

Standard detection training loop.

---

### Evaluation

```
pycocotools
```

Metrics:

```
mAP
IoU
Dice
```

---

# 3.3 U-Net

Architecture:

```
Encoder
Decoder
Skip connections
```

---

### Model

```python
class UNet(nn.Module):
```

Output:

```
5-channel segmentation mask
```

---

### Post Processing

Required by project. 

Steps:

```
1 threshold mask
2 connected components
3 bounding boxes
4 majority class vote
```

---

### Connected Components

```python
num_labels,labels=cv2.connectedComponents(mask)
```

---

# PHASE 4: Unified Training Pipeline

Same split for all models.

```
train.txt
val.txt
test.txt
```

Hyperparameters (Colab safe):

```
epochs = 30
batch = 8
lr = 1e-4
img_size = 640
```

---

# PHASE 5: Deliverables Preparation

Required by project spec. 

---

# Folder Structure

```
submission/

classification/
   train.ipynb
   model.pt

yolo/
   train.ipynb
   best.pt

mask_rcnn/
   train.ipynb
   model.pt

unet/
   train.ipynb
   model.pt

dataloader.py
preprocessing.py

results/
   metrics.csv
   plots/

report.pdf
```

---

# Upload Best Model to HuggingFace

```python
from huggingface_hub import HfApi

api=HfApi()

api.upload_file(
 path_or_fileobj="best_model.pt",
 path_in_repo="model.pt",
 repo_id="username/fashion-detection"
)
```

---

# Inference Function

Required for hidden test.

```python
def inference(image):

    preds=model(image)

    output={
       "boxes":boxes,
       "labels":labels,
       "masks":masks
    }

    return output
```

---

# FINAL REPORT TEMPLATE

```
1 Introduction
2 Dataset & Preprocessing
3 Classification Model
4 Detection Models
5 Experimental Setup
6 Results
7 Discussion
8 Conclusion
```

---

# 10-DAY IMPLEMENTATION PLAN

### Day 1

Dataset exploration
Top-5 categories

### Day 2

Preprocessing pipeline

### Day 3

Dataset classes

### Day 4

Classification model

### Day 5

Metrics + evaluation

### Day 6

YOLOv8 training

### Day 7

Mask R-CNN training

### Day 8

U-Net segmentation

### Day 9

Evaluation + comparison

### Day 10

Report + HuggingFace upload

---

If you want, I can also give you the **FULL Kaggle/Colab notebook pipeline (≈1200 lines)** that implements **the entire project end-to-end** so you can literally run it cell-by-cell and finish the project much faster.
