import torch
import logging
from pathlib import Path
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from torch import optim
from dataset.dataset import get_dataset
from model.model_pytorch import AdaIN, decoder, vgg
from utils.utils import set_seed, EarlyStopping
from utils.trainer_adain import Trainer


logger = logging.getLogger()
logging.basicConfig(format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
                    datefmt="%m/%d/%Y %H:%M:%S",
                    level=logging.INFO)

if __name__ == "__main__":
    DATA_SEED = 0
    TARGET_TRAIN_RATIO = 0.3
    DATASET = "OfficeHome" # DomainNet : ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"]  / OfficeHome : ["Art", "Clipart", "Product", "Real_World"]
    SOURCE = "Art"
    TARGET = "Clipart"
    
    BATCH_SIZE = 64
    EPOCHS = 500
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 5e-5

    CONTENT_WEIGHT = 0.5
    STYLE_WEIGHT = 0.5

    # Checkpoint path
    VGG_CHECKPOINT = Path("./checkpoints/vgg19_weights/vgg19-dcbb9e9d.pth")

    DA_CHECKPOINT = Path(f"./checkpoints/{DATASET}/ratio_{TARGET_TRAIN_RATIO}/AdaIN/"f"{SOURCE}_{TARGET}_adain.pt")
    DA_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    (source_train_dataset, source_val_dataset, source_test_dataset,
     target_train_dataset, target_val_dataset, target_test_dataset,
     source_len, target_len) = get_dataset(
        root="./data",
        dataset=DATASET, 
        source_domain=SOURCE, target_domain=TARGET,
        source_train_ratio=0.75, source_val_ratio=0.15, source_test_ratio=0.1,
        target_train_ratio=TARGET_TRAIN_RATIO, target_val_ratio=0.1, target_test_ratio=0.1,
        image_size=224, data_seed=DATA_SEED)
    
    logger.info("Domain Adaption target to Source style mixing Training start...")
    logger.info(f"Dataset: {DATASET}, Source Domain: {SOURCE}, Target Domain: {TARGET}")
    logger.info(f"Data Seed: {DATA_SEED}")
    logger.info(f"Target Train Ratio: {TARGET_TRAIN_RATIO}\n")
    logger.info(f"Style Weight: {STYLE_WEIGHT}\n")


    logger.info("[Source dataset]")
    logger.info(f"Train: {len(source_train_dataset)} ({len(source_train_dataset) / source_len * 100:.2f}%), "
                f"Val: {len(source_val_dataset)} ({len(source_val_dataset) / source_len * 100:.2f}%), "
                f"Test: {len(source_test_dataset)} ({len(source_test_dataset) / source_len * 100:.2f}%)")
    logger.info(f"Used: {len(source_train_dataset) + len(source_val_dataset) + len(source_test_dataset)} "
                f"({(len(source_train_dataset) + len(source_val_dataset) + len(source_test_dataset)) / source_len * 100:.2f}%), "
                f"Total: {source_len}\n")

    logger.info("[Target dataset]")
    logger.info(f"Train: {len(target_train_dataset)} ({len(target_train_dataset) / target_len * 100:.2f}%), "
                f"Val: {len(target_val_dataset)} ({len(target_val_dataset) / target_len * 100:.2f}%), "
                f"Test: {len(target_test_dataset)} ({len(target_test_dataset) / target_len * 100:.2f}%)")

    logger.info(f"Used: {len(target_train_dataset) + len(target_val_dataset) + len(target_test_dataset)} "
                f"({(len(target_train_dataset) + len(target_val_dataset) + len(target_test_dataset)) / target_len * 100:.2f}%), "
                f"Total: {target_len}\n")


    # Source loader
    source_trainloader = DataLoader(source_train_dataset, sampler=RandomSampler(source_train_dataset), batch_size=BATCH_SIZE, num_workers=3, pin_memory=True, persistent_workers=True, drop_last=False)
    source_valoader = DataLoader(source_val_dataset,sampler=SequentialSampler(source_val_dataset), batch_size=16, drop_last=False)
    # source_testloader = DataLoader(source_test_dataset, sampler=SequentialSampler(source_test_dataset), batch_size=EVAL_BATCH_SIZE, drop_last=False)
    # Target loader
    target_trainloader = DataLoader(target_train_dataset, sampler=RandomSampler(target_train_dataset), batch_size=BATCH_SIZE, num_workers=3, pin_memory=True, persistent_workers=True, drop_last=False)
    target_valoader = DataLoader(target_val_dataset, sampler=SequentialSampler(target_val_dataset), batch_size=16, drop_last=False)
    # target_testloader = DataLoader(target_test_dataset, sampler=SequentialSampler(target_test_dataset), batch_size=EVAL_BATCH_SIZE, drop_last=False)

    vgg.load_state_dict(torch.load(VGG_CHECKPOINT, map_location="cpu", weights_only=True))
    encoder = vgg.features[:21]

    model = AdaIN(encoder=encoder, decoder=decoder, mixing_weight=1.0).to(device)
    early_stopping = EarlyStopping(patience=50, verbose=True, delta=0.0, path=str(DA_CHECKPOINT))
    optimizer = optim.Adam(model.decoder.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    trainer = Trainer(
        model=model,
        source_trainloader=source_trainloader, source_valoader=source_valoader,
        target_trainloader=target_trainloader, target_valoader=target_valoader,
        epochs=EPOCHS,
        content_weight=CONTENT_WEIGHT,
        style_weight=STYLE_WEIGHT,
        optimizer=optimizer,
        scheduler=scheduler,
        early_stopping=early_stopping,
        use_amp=True,
        device=device
    )

    trainer.training()
