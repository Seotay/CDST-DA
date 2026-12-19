
"""Train the AdaIN decoder with content and style losses."""

import time
import torch
from tqdm import tqdm
from utils.utils import format_time


class Trainer:
    def __init__(self, model, source_trainloader, source_valoader, target_trainloader, target_valoader,
                 epochs, optimizer, content_weight=1.0, style_weight=1.0, scheduler=None,
                 early_stopping=None, use_amp=True, device=None):

        self.device = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.source_trainloader = source_trainloader
        self.source_valoader = source_valoader
        self.target_trainloader = target_trainloader
        self.target_valoader = target_valoader
        self.epochs = epochs
        self.optimizer = optimizer
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.scheduler = scheduler
        self.early_stopping = early_stopping
        self.use_amp = use_amp and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)



    @staticmethod
    def _next_batch(iterator, loader):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        return batch, iterator

    @staticmethod
    def _match_target_batch(source_x, target_x):
        # The two loaders can have different sizes, especially in their last batches.
        indices = torch.randint(target_x.size(0), (source_x.size(0),), device=target_x.device)
        return target_x.index_select(0, indices)

    def training(self):
        total_start = time.perf_counter()

        for epoch in range(self.epochs):
            train_metrics = self.train_one_epoch(epoch)
            val_metrics = self.evaluate(self.source_valoader, self.target_valoader, "Validation Evaluating...")

            self._print_summary(epoch, train_metrics, val_metrics)

            if self.scheduler is not None:
                self.scheduler.step()

            if self.early_stopping is not None:
                self.early_stopping(-val_metrics["loss"], self.model)

                if self.early_stopping.early_stop:
                    print("Early stopping triggered...")
                    break

        print("\n[Results Summary]")
        print(f"Total training time: {format_time(time.perf_counter() - total_start)}")

        if self.early_stopping is not None:
            self.early_stopping.load_best_model(self.model, self.device)
            print("Loaded best model.")

            val_metrics = self.evaluate(self.source_valoader, self.target_valoader, "Best Model Validation Evaluating...")
            print(f"[Best Model Validation] {self._loss_row(val_metrics)}")

    def train_one_epoch(self, epoch=None):
        source_iter = iter(self.source_trainloader)
        target_iter = iter(self.target_trainloader)
        num_steps = max(len(self.source_trainloader), len(self.target_trainloader))

        self.model.eval()
        self.model.decoder.train()

        totals = {"loss": 0.0, "content_loss": 0.0, "style_loss": 0.0}
        desc = "Training" if epoch is None else f"Training {epoch + 1}/{self.epochs}"

        for _ in tqdm(range(num_steps), desc=desc, leave=False):
            (source_x, _), source_iter = self._next_batch(source_iter, self.source_trainloader)
            (target_x, _), target_iter = self._next_batch(target_iter, self.target_trainloader)

            source_x = source_x.to(self.device, non_blocking=True)
            target_x = target_x.to(self.device, non_blocking=True)
            target_x = self._match_target_batch(source_x, target_x)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                content_loss, style_loss = self.model(source_x, target_x)

                loss = self.content_weight * content_loss + self.style_weight * style_loss

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            totals["loss"] += loss.item()
            totals["content_loss"] += content_loss.item()
            totals["style_loss"] += style_loss.item()

        return {key: value / num_steps for key, value in totals.items()}

    @torch.no_grad()
    def evaluate(self, source_loader, target_loader, loader_name="Evaluating..."):
        self.model.eval()

        source_iter = iter(source_loader)
        target_iter = iter(target_loader)
        num_steps = max(len(source_loader), len(target_loader))

        totals = {"loss": 0.0, "content_loss": 0.0, "style_loss": 0.0}

        for _ in tqdm(range(num_steps), desc=loader_name, leave=False):
            (source_x, _), source_iter = self._next_batch(source_iter, source_loader)
            (target_x, _), target_iter = self._next_batch(target_iter, target_loader)

            source_x = source_x.to(self.device, non_blocking=True)
            target_x = target_x.to(self.device, non_blocking=True)
            target_x = self._match_target_batch(source_x, target_x)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                content_loss, style_loss = self.model(source_x, target_x)

                loss = self.content_weight * content_loss + self.style_weight * style_loss

            totals["loss"] += loss.item()
            totals["content_loss"] += content_loss.item()
            totals["style_loss"] += style_loss.item()

        return {key: value / num_steps for key, value in totals.items()}

    @staticmethod
    def _loss_row(metrics):
        return (f"Loss: {metrics['loss']:.6f}, "
                f"Content: {metrics['content_loss']:.6f}, "
                f"Style: {metrics['style_loss']:.6f}")

    def _print_summary(self, epoch, train_metrics, val_metrics):
        print(f"\n[Epoch {epoch + 1}] [Train] {self._loss_row(train_metrics)}")
        print(f"[Epoch {epoch + 1}] [Validation] {self._loss_row(val_metrics)}")
