import os
import pandas as pd
import argparse
from sklearn.model_selection import train_test_split

def prepare_dataset(image_dir: str, labels_csv: str, output_dir: str, test_size: float = 0.2):
    """
    Prepare dataset by splitting into train, validation, and test sets.
    Prevents data leakage by splitting at writer-level if writer_id is available.
    """
    if not os.path.exists(labels_csv):
        print(f"Labels CSV not found at {labels_csv}. Skipping dataset preparation.")
        return
        
    df = pd.read_csv(labels_csv)
    
    # Check if writer_id exists for grouped splitting
    if 'writer_id' in df.columns:
        writers = df['writer_id'].unique()
        train_writers, test_writers = train_test_split(writers, test_size=test_size, random_state=42)
        train_df = df[df['writer_id'].isin(train_writers)]
        test_df = df[df['writer_id'].isin(test_writers)]
        
        # Split train further into train/val
        train_writers, val_writers = train_test_split(train_df['writer_id'].unique(), test_size=0.1, random_state=42)
        val_df = train_df[train_df['writer_id'].isin(val_writers)]
        train_df = train_df[train_df['writer_id'].isin(train_writers)]
    else:
        train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
        train_df, val_df = train_test_split(train_df, test_size=0.1, random_state=42)
        
    os.makedirs(output_dir, exist_ok=True)
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    val_df.to_csv(os.path.join(output_dir, "val.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    print(f"Dataset prepared successfully. Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir", default="data/ocr_images")
    parser.add_argument("--labels", default="data/ocr_labels.csv")
    parser.add_argument("--out", default="data/split_dataset")
    args = parser.parse_args()
    
    prepare_dataset(args.img_dir, args.labels, args.out)
