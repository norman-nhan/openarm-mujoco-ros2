from ultralytics import YOLO

# Load a model
model = YOLO("yolo26n-seg.pt")  # load an official model

# Predict with the model
results = model("https://ultralytics.com/images/bus.jpg")  # predict on an image
# results = model("/ros2_ws/ycb_objs.png") # (B, preds) | one image so B=1

# Access the results
print("number of preds: ", len(results[0].boxes))
for result in results:
    xy = result.masks.xy  # mask polygons in pixel coordinates
    xyn = result.masks.xyn  # normalized mask polygons
    masks = result.masks.data  # binary masks, shape (N,H,W), dtype torch.uint8
    class_ids = result.boxes.cls.tolist()
    for id in class_ids:
        print(result.names[id])
