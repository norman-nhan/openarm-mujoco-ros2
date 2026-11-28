from pathlib import Path
import cv2
import supervision as sv
import numpy as np
import torch
import torchvision
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from mobile_sam import SamPredictor, sam_model_registry

MOBILE_SAM_CHECKPOINT_PATH = "/ros2_ws/src/openarm_mujoco_control/weights/mobile_sam.pt"
BOX_THRESHOLD = 0.3
TEXT_THRESHOLD = 0.3
NMS_THRESHOLD = 0.8

# out paths
OUT_DIR = Path("/ros2_ws/test_results/")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE_BOX = OUT_DIR / "groundingdino_annotated_image.jpg"
OUT_FILE_BIN_MASK = OUT_DIR / "grounded_mobile_sam_bin_mask.jpg"
OUT_FILE_SEG = OUT_DIR / "grounded_mobile_sam_annotated_image.jpg"

def load_ground_dino_model(
    model_id = "IDEA-Research/grounding-dino-base",
    device = "cuda"
):
    # model_id = "IDEA-Research/grounding-dino-tiny"
    processor = AutoProcessor.from_pretrained(model_id)
    grounding_dino_model = (
        AutoModelForZeroShotObjectDetection
        .from_pretrained(model_id)
        .to(device)
        .eval()
    )
    return grounding_dino_model, processor

def load_mobile_sam(
    ckpt = MOBILE_SAM_CHECKPOINT_PATH, 
    device = "cuda"
):
    mobile_sam = sam_model_registry["vit_t"](
        checkpoint=ckpt
    )
    mobile_sam.to(device)
    mobile_sam.eval()
    sam_predictor = SamPredictor(mobile_sam)
    return sam_predictor


def infer_gdino(
    model,
    processor,
    image,
    img_h,
    img_w,
    caption,
    device="cuda",
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD,
):
    # ==========================================
    # 4. GroundingDINO inference
    # ==========================================
    inputs = processor(
        images=image,
        text=caption,
        return_tensors="pt"
    ).to(device)
    
    with torch.inference_mode():
        outputs = model(**inputs)

    # ==========================================
    # 5. GroundingDINO postprocessing
    # ==========================================
    results = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(img_h, img_w)]
    )[0]

    boxes = results["boxes"]
    scores = results["scores"]

    text_labels = results.get(
        "text_labels", results.get("labels")
    )
    return boxes, scores, text_labels


def run_nms(
    boxes, 
    scores,
    text_labels,
    threshold=NMS_THRESHOLD
):
    # ==========================================
    # 6. Non-Maximum Suppression
    # ==========================================
    nms_idx = torchvision.ops.nms(
        boxes,
        scores,
        threshold
    )

    boxes = boxes[nms_idx].cpu().numpy()
    scores = scores[nms_idx].cpu().numpy()

    text_labels = [
        text_labels[i] for i in nms_idx.tolist()
    ]

    return boxes, scores, text_labels


def get_sv_detections_and_labels(
    boxes,
    scores,
    text_labels,
):
    # ==========================================
    # 7. Convert to Supervision detections
    # ==========================================
    classes = list(dict.fromkeys(text_labels))

    class_ids = np.array(
        [classes.index(label) for label in text_labels],
        dtype=np.int32
    )

    detections = sv.Detections(
        xyxy=boxes,
        confidence=scores,
        class_id=class_ids
    )

    labels = [
        f"{label} {score:.2f}"
        for label, score in zip(text_labels, scores)
    ]

    return detections, labels


def infer_sam(
    sam_predictor,
    image,
    detections
):
    # ==========================================
    # 9. MobileSAM segmentation
    # ==========================================
    sam_predictor.set_image(image)
    result_masks = []
    for box in detections.xyxy:
        masks, mask_scores, logits = sam_predictor.predict(
            box=box,
            multimask_output=True
        )
        best_idx = np.argmax(mask_scores)
        result_masks.append(masks[best_idx])
    detections.mask = np.stack(result_masks, axis=0)
    # print(f"Mask shape: {detections.mask.shape}")
    return detections


def save_segmentation_results(
    image,
    detections,
    labels,
    out_box_file: str|Path = OUT_FILE_BOX,
    out_seg_file: str|Path = OUT_FILE_SEG,
    out_bimask_file: str|Path = OUT_FILE_BIN_MASK,
):
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    mask_annotator = sv.MaskAnnotator()
    # ==========================================
    # 8. Visualize bounding boxes
    # ==========================================
    img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    annotated_image = box_annotator.annotate(
        scene=img_bgr.copy(),
        detections=detections
    )

    annotated_image = label_annotator.annotate(
        scene=annotated_image,
        detections=detections,
        labels=labels
    )
    cv2.imwrite(out_box_file, annotated_image)
    # ==========================================
    # 11. Visualize segmentation results
    # ==========================================
    annotated_image = mask_annotator.annotate(
        scene=annotated_image,
        detections=detections
    )
    cv2.imwrite(out_seg_file, annotated_image)
    # ==========================================
    # 10. Save binary mask
    # ==========================================
    binary_mask = detections.mask[0].astype(np.uint8) * 255
    cv2.imwrite(out_bimask_file, binary_mask)