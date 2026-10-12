import os, shutil, random

def split_train_val(raw_dir, train_dir, val_dir, split_ratio=0.8):
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    images = [f for f in os.listdir(raw_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    random.shuffle(images)
    split_idx = max(1, int(len(images) * split_ratio))  # kam se kam 1 train mein rahe

    for img in images[:split_idx]:
        shutil.copy(os.path.join(raw_dir, img), os.path.join(train_dir, img))
    for img in images[split_idx:]:
        shutil.copy(os.path.join(raw_dir, img), os.path.join(val_dir, img))
    print(f"{os.path.basename(raw_dir)}: {split_idx} train, {len(images)-split_idx} val")

base = "tractor_datasets/escorts_verification"
for class_name in os.listdir(f"{base}/raw"):
    split_train_val(
        f"{base}/raw/{class_name}",
        f"{base}/train/{class_name}",
        f"{base}/val/{class_name}"
    )

print("Done! ")
