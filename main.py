
import torch
import logging
from pathlib import Path
from torch.utils.data import (DataLoader, RandomSampler, SequentialSampler)
from torch import optim
from dataset.dataset import get_dataset
from model.model import AdaIN, decoder, vgg
from utils.utils import set_seed, EarlyStopping
from utils.trainer import Trainer

logger = logging.getLogger()
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s - %(message)s", datefmt="%m/%d/%Y %H:%M:%S", level=logging.INFO)


if __name__ == "__main__":
    DATA_SEED = 0
    TARGET_TRAIN_RATIO = 0.1

    DATASET = "OfficeHome"
    SOURCE = "Product"
    TARGET = "Clipart"

    BATCH_SIZE = 8

    EPOCHS = 100
    PATIENCE = 20

    NUM_CLASSES = 65
    MIXING_WEIGHT = 1.0

    # Learning Rates
    DECODER_LR = 1e-5
    ENCODER_LR = 3e-5
    CLASSIFIER_LR = 1e-3
    WEIGHT_DECAY = 5e-5

    # ENCODER_LR = 1e-3
    # CLASSIFIER_LR = 1e-3
    # WEIGHT_DECAY = 1e-4

    # Loss Weights
    CONTENT_WEIGHT = 0.1
    STYLE_WEIGHT = 0.1
    CLS_WEIGHT = 1.0


    ADAIN_CHECKPOINT = Path(f"./checkpoints/{DATASET}/"f"ratio_{TARGET_TRAIN_RATIO}/AdaIN/weight0.5_0.5/"f"{SOURCE}_{TARGET}_adain.pt")

    # New joint-training checkpoint
    DA_CHECKPOINT = Path(f"./checkpoints/{DATASET}/"f"ratio_{TARGET_TRAIN_RATIO}/AdaIN_cls/"f"{SOURCE}_{TARGET}_joint.pt")
    DA_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)


    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # ==================================================
    # 4. Dataset
    # ==================================================
    (source_train_dataset, source_val_dataset, source_test_dataset,
      target_train_dataset, target_val_dataset, target_test_dataset, source_len, target_len) = get_dataset(
        root="./data",
        dataset=DATASET,
        source_domain=SOURCE,
        target_domain=TARGET,
        source_train_ratio=0.75,
        source_val_ratio=0.15,
        source_test_ratio=0.1,
        target_train_ratio=TARGET_TRAIN_RATIO,
        target_val_ratio=0.1,
        target_test_ratio=0.1,
        image_size=224,
        data_seed=DATA_SEED
    )

    logger.info("AdaIN + Classification Joint Training start...")
    logger.info(f"Dataset: {DATASET}, "f"Source: {SOURCE}, Target: {TARGET}")
    logger.info(f"Data Seed: {DATA_SEED}")
    logger.info(f"Target Train Ratio: {TARGET_TRAIN_RATIO}")
    logger.info(f"Loss Weights - Content: {CONTENT_WEIGHT}, "f"Style: {STYLE_WEIGHT}, "f"Classification: {CLS_WEIGHT}")
    logger.info("[Source dataset]")

    logger.info(f"Train: {len(source_train_dataset)} "f"({len(source_train_dataset) / source_len * 100:.2f}%), "
                f"Val: {len(source_val_dataset)} "f"({len(source_val_dataset) / source_len * 100:.2f}%), "
                f"Test: {len(source_test_dataset)} "f"({len(source_test_dataset) / source_len * 100:.2f}%)")
    logger.info(f"Total: {source_len}\n")
    
    logger.info("[Target dataset]")
    logger.info(f"Train: {len(target_train_dataset)} "f"({len(target_train_dataset) / target_len * 100:.2f}%), "
        f"Val: {len(target_val_dataset)} "f"({len(target_val_dataset) / target_len * 100:.2f}%), "
        f"Test: {len(target_test_dataset)} "f"({len(target_test_dataset) / target_len * 100:.2f}%)")
    logger.info(f"Total: {target_len}\n")



    source_trainloader = DataLoader(source_train_dataset, sampler=RandomSampler(source_train_dataset), batch_size=BATCH_SIZE, num_workers=3, pin_memory=True, persistent_workers=True, drop_last=False)
    source_valoader = DataLoader(source_val_dataset, sampler=SequentialSampler(source_val_dataset), batch_size=16, drop_last=False)
    source_testloader = DataLoader(source_test_dataset, sampler=SequentialSampler(source_test_dataset), batch_size=16, drop_last=False)

    target_trainloader = DataLoader(target_train_dataset, sampler=RandomSampler(target_train_dataset), batch_size=BATCH_SIZE, num_workers=3, pin_memory=True, persistent_workers=True, drop_last=False)
    target_valoader = DataLoader(target_val_dataset, sampler=SequentialSampler(target_val_dataset), batch_size=16, drop_last=False)
    target_testloader = DataLoader(target_test_dataset, sampler=SequentialSampler(target_test_dataset), batch_size=16, drop_last=False)
    
    # Load the pretrained AdaIN encoder and decoder.
    if not ADAIN_CHECKPOINT.is_file():
        raise FileNotFoundError(f"AdaIN checkpoint not found: {ADAIN_CHECKPOINT}")

    encoder = vgg.features[:21]
    model = AdaIN(encoder=encoder, decoder=decoder, mixing_weight=MIXING_WEIGHT, num_classes=NUM_CLASSES)
    state_dict = torch.load(ADAIN_CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    logger.info(f"Loaded pretrained AdaIN encoder and decoder: {ADAIN_CHECKPOINT}")
    model = model.to(device)


    optimizer = optim.AdamW([
            {"params": model.decoder.parameters(), "lr": DECODER_LR},
            {"params": [p for name, p in model.resnet.named_parameters() if not name.startswith("fc.")], "lr": ENCODER_LR},
            {"params": model.resnet.fc.parameters(), "lr": CLASSIFIER_LR}
            ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    early_stopping = EarlyStopping(patience=PATIENCE, verbose=True, delta=0.0, path=str(DA_CHECKPOINT))

    trainer = Trainer(
        model=model,
        source_trainloader=source_trainloader, source_valoader=source_valoader, source_testloader=source_testloader,
        target_trainloader=target_trainloader, target_valoader=target_valoader, target_testloader=target_testloader,
        epochs=EPOCHS, num_classes=NUM_CLASSES, content_weight=CONTENT_WEIGHT, style_weight=STYLE_WEIGHT, cls_weight=CLS_WEIGHT,
        optimizer=optimizer, scheduler=scheduler, early_stopping=early_stopping,
        use_amp=True, device=device)

    trainer.training()

