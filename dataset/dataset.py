from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from pathlib import Path
from dataset.config import OFFICE_HOME_CLASS, DOMAINNET_CLASS, IMAGE_EXTENSIONS


def read__txtfile(root="./data", dataset="OfficeHome", txt_file="..", domain=".."):
    root = Path(root)
    txt_path = root / dataset / txt_file

    records = []

    with txt_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip('\n') # Ex. "./Art/Drill/00014.jpg 0\n" -> "./Art/Drill/00014.jpg 0"

            if not line:
                continue

            parts = line.split() # Ex.  "./Art/Drill/00014.jpg 0" -> ["./Art/Drill/00014.jpg", "0"]

            if len(parts) != 2:
                raise ValueError(f"Invalid line at {txt_path}:{line_no}. "f"Expected '<relative_path> <label>', but got: {line}")

            img_path, label = parts
            img_path = root / dataset / img_path # Ex. ./Art/Drill/00014.jpg

            suffix = img_path.suffix.lower() # Ex. 00014.JPG -> .jpg

            if suffix not in IMAGE_EXTENSIONS:
                raise ValueError(f"Unsupported image extension at "f"{txt_path}:{line_no}: {img_path}")

            if not img_path.is_file():
                raise FileNotFoundError(f"Image listed in {txt_path} is missing: "f"{img_path}")

            records.append(
                {"file_name": str(img_path), "label": int(label),
                 "class_name": img_path.parent.name, "domain": domain
                 })
    return records


def get_dataset(root="./data", dataset="OfficeHome", source_domain='Art', target_domain='Art',
                source_train_ratio=0.75, source_val_ratio=0.15, source_test_ratio=0.1,
                target_train_ratio=0.30, target_val_ratio=0.1, target_test_ratio=0.1,
                image_size=224, data_seed=42):
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            # transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    source_records = read__txtfile(root=root, dataset=dataset, txt_file=f"{source_domain}_filtered.txt", domain=source_domain)
    target_records = read__txtfile(root=root, dataset=dataset, txt_file=f"{target_domain}_filtered.txt", domain=target_domain)

    source_labels = np.array([record["label"] for record in source_records], dtype=np.int64)
    target_labels = np.array([record["label"] for record in target_records], dtype=np.int64)

    
    source_train_idx, source_val_idx, source_test_idx = train_val_test_split(
        source_labels,
        train_ratio=source_train_ratio,
        val_ratio=source_val_ratio,
        test_ratio=source_test_ratio,
        data_seed=data_seed,
    )
    target_train_idx, target_val_idx, target_test_idx = train_val_test_split(
        target_labels,
        train_ratio=target_train_ratio,
        val_ratio=target_val_ratio,
        test_ratio=target_test_ratio,
        data_seed=data_seed,
    )


    source_train_dataset = ImageDataset(dataset = dataset, records=source_records, idx=source_train_idx, transform=transform)
    source_val_dataset = ImageDataset(dataset = dataset, records=source_records, idx=source_val_idx, transform=transform)
    source_test_dataset = ImageDataset(dataset = dataset, records=source_records, idx=source_test_idx, transform=transform)

    target_train_dataset = ImageDataset(dataset = dataset, records=target_records, idx=target_train_idx, transform=transform)
    target_val_dataset = ImageDataset(dataset = dataset, records=target_records, idx=target_val_idx, transform=transform)
    target_test_dataset = ImageDataset(dataset = dataset, records=target_records, idx=target_test_idx, transform=transform)

    return (source_train_dataset, source_val_dataset, source_test_dataset,
        target_train_dataset, target_val_dataset, target_test_dataset,
        len(source_records), len(target_records))



def train_val_test_split(labels, train_ratio=0.75, val_ratio=0.15, test_ratio=0.1, data_seed=42):
    rng = np.random.RandomState(data_seed)
    train_idx, val_idx, test_idx = [], [], []
    labels = np.asarray(labels)

    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)

        n = len(idx)
        n_train = int(np.floor(n * train_ratio))
        n_val = int(np.floor(n * val_ratio))
        n_test = int(np.floor(n * test_ratio))


        train_idx.extend(idx[:n_train])
        val_idx.extend(idx[n_train : n_train + n_val])
        test_idx.extend(idx[n_train + n_val : n_train + n_val + n_test])
    return np.array(train_idx), np.array(val_idx), np.array(test_idx)



class ImageDataset(Dataset):
    def __init__(self, records, idx=None, dataset=None, transform=None):
        self.records = [records[i] for i in idx]
        self.file_name = [record["file_name"] for record in self.records]
        self.labels = np.array([record["label"] for record in self.records], dtype=np.int64)
        self.transform = transform

        if dataset == "OfficeHome":
            self.class_names = OFFICE_HOME_CLASS
        elif dataset == "DomainNet":
            self.class_names = DOMAINNET_CLASS
        
        self.num_classes = len(self.class_names)

    def __len__(self):
        return len(self.file_name)

    def __getitem__(self, index):
        file_name, target = self.file_name[index], self.labels[index]
        with Image.open(file_name) as img:
            img = img.convert("RGB")

        if self.transform is not None:
            img = self.transform(img)
        return img, target


def print_data_stats(name, dataset, max_classes=None):
    labels_array = np.asarray(dataset.labels)
    unique_labels, unique_counts = np.unique(labels_array, return_counts=True)
    counts = dict(zip(unique_labels.tolist(), unique_counts.tolist()))
    total = len(dataset)
    labels = sorted(counts)
    if max_classes is not None:
        labels = labels[:max_classes]

    print(f"\n[{name}]")
    print(f"Total: {total}")

    for label in labels:
        count = counts.get(label, 0)
        ratio = (count / total * 100) if total > 0 else 0.0
        class_name = dataset.class_names[label]
        print(f"{label} ({class_name}): {count} ({ratio:.2f}%)")

    if max_classes is not None and len(counts) > max_classes:
        print(f"... {len(counts) - max_classes} more classes")



if __name__ == "__main__":
    (source_train_dataset, source_val_dataset, source_test_dataset,
     target_train_dataset, target_val_dataset, target_test_dataset,
     source_len, target_len) = get_dataset(
        root="./data",
        dataset="DomainNet", # DomainNet : ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]  / OfficeHome : ["Art", "Clipart", "Product", "Real_World"]
        source_domain="infograph",
        target_domain="clipart",
        image_size=224,
        source_train_ratio=0.75, source_val_ratio=0.15, source_test_ratio=0.1,
        target_train_ratio=0.30, target_val_ratio=0.1, target_test_ratio=0.1,
        data_seed=0,
    )

    print("Num classes:", source_train_dataset.num_classes)
    print("\n[Source]")
    print("Total size:", source_len)
    print(f"Train size: {len(source_train_dataset)} "f"({len(source_train_dataset) / source_len * 100:.2f}%)")
    print(f"Val size: {len(source_val_dataset)} "f"({len(source_val_dataset) / source_len * 100:.2f}%)")
    print(f"Test size: {len(source_test_dataset)} "f"({len(source_test_dataset) / source_len * 100:.2f}%)")
    print(f"Source used size: {len(source_train_dataset) + len(source_val_dataset) + len(source_test_dataset)}")


    print("\n[Target]")
    print("Total size:", target_len)
    print(f"Train size: {len(target_train_dataset)} " f"({len(target_train_dataset) / target_len * 100:.2f}%)")
    print(f"Val size: {len(target_val_dataset)} "f"({len(target_val_dataset) / target_len * 100:.2f}%)")
    print(f"Test size: {len(target_test_dataset)} "f"({len(target_test_dataset) / target_len * 100:.2f}%)")
    print(f"Target used size: {len(target_train_dataset) + len(target_val_dataset) + len(target_test_dataset)} ")


    # print_data_stats("Source train", source_train_dataset, max_classes=20)
    # print_data_stats("Source val", source_val_dataset, max_classes=20)
    # print_data_stats("Source test", source_test_dataset, max_classes=20)
    # print_data_stats("Target train", target_train_dataset, max_classes=20)
    # print_data_stats("Target val", target_val_dataset, max_classes=20)
    # print_data_stats("Target test", target_test_dataset, max_classes=20)
