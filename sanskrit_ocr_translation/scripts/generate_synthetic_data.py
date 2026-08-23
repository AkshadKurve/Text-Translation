import os
import cv2
import numpy as np
import pandas as pd
import argparse
import random

def generate_shape_image(class_id, img_size=64):
    """
    Generates a synthetic image with a specific shape based on the class ID.
    This allows the CNN to actually learn distinct features and reach high accuracy.
    """
    img = np.zeros((img_size, img_size), dtype=np.uint8)
    
    # Add random noise background
    noise = np.random.randint(0, 50, (img_size, img_size), dtype=np.uint8)
    img = cv2.add(img, noise)
    
    # Base shapes on class_id modulo 4
    shape_type = class_id % 4
    color = 200 + random.randint(0, 55)
    
    center = (img_size // 2 + random.randint(-5, 5), img_size // 2 + random.randint(-5, 5))
    size = random.randint(10, 20)
    
    if shape_type == 0: # Circle
        cv2.circle(img, center, size, color, -1)
    elif shape_type == 1: # Rectangle
        pt1 = (center[0] - size, center[1] - size)
        pt2 = (center[0] + size, center[1] + size)
        cv2.rectangle(img, pt1, pt2, color, -1)
    elif shape_type == 2: # Triangle
        pts = np.array([
            [center[0], center[1] - size],
            [center[0] - size, center[1] + size],
            [center[0] + size, center[1] + size]
        ], np.int32)
        cv2.fillPoly(img, [pts], color)
    else: # Cross
        cv2.line(img, (center[0]-size, center[1]), (center[0]+size, center[1]), color, max(1, size//3))
        cv2.line(img, (center[0], center[1]-size), (center[0], center[1]+size), color, max(1, size//3))
        
    # To make class_id uniquely identifiable if there are >4 classes, we add text
    cv2.putText(img, str(class_id), (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,), 1, cv2.LINE_AA)
        
    return img

def generate_synthetic_data(output_dir: str, num_samples: int = 1000, num_classes: int = 148):
    """
    Generates a synthetic dataset and splits it into train/val.
    """
    os.makedirs(output_dir, exist_ok=True)
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)
    
    data = []
    
    print(f"Generating {num_samples} synthetic samples across {num_classes} classes...")
    for i in range(num_samples):
        class_id = random.randint(0, num_classes - 1)
        img = generate_shape_image(class_id)
        
        filename = f"synth_{i:05d}.jpg"
        filepath = os.path.join(images_dir, filename)
        cv2.imwrite(filepath, img)
        
        data.append({"filename": filename, "label": class_id})
        
    df = pd.DataFrame(data)
    
    # Train/Val Split (80/20)
    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)
    
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    
    print(f"Dataset generated at {output_dir}")
    print(f"Train samples: {len(train_df)}, Val samples: {len(val_df)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/synthetic_dataset", help="Output directory")
    parser.add_argument("--samples", type=int, default=2000, help="Number of total samples")
    parser.add_argument("--classes", type=int, default=148, help="Number of classes (default 148 for Middle Zone)")
    args = parser.parse_args()
    
    generate_synthetic_data(args.out, args.samples, args.classes)
