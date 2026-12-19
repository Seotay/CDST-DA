import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from utils.utils import compute_metrics, format_time


class Trainer:
    """Bidirectional AdaIN training with content, style, and classification losses."""

    def __init__(self, model, source_trainloader, source_valoader, source_testloader,
                 target_trainloader, target_valoader, target_testloader,
                 epochs, optimizer, num_classes=65,
                 content_weight=1.0, style_weight=1.0, cls_weight=1.0,
                 scheduler=None, early_stopping=None, use_amp=True, device=None):
        
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device)
        self.source_trainloader = source_trainloader
        self.source_valoader = source_valoader
        self.source_testloader = source_testloader
        self.target_trainloader = target_trainloader
        self.target_valoader = target_valoader
        self.target_testloader = target_testloader
        self.epochs = epochs
        self.optimizer = optimizer
        self.num_classes = num_classes
        self.content_weight = content_weight
        self.style_weight = style_weight
        self.cls_weight = cls_weight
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
    def _match_target_batch(content_x, style_x):
        indices = torch.randint(style_x.size(0), (content_x.size(0),), device=style_x.device)
        return style_x.index_select(0, indices)

    def training(self):
        total_start = time.perf_counter()
        
        for epoch in range(self.epochs):
            train_loss, train_metrics = self.train_one_epoch(epoch)
            s_val_loss, s_val_metrics = self.evaluate(self.source_valoader, "Source Validation Evaluating...")
            t_val_loss, t_val_metrics = self.evaluate(self.target_valoader, "Target Validation Evaluating...")

            self._print_train_summary(epoch, train_loss, train_metrics)
            self._print_validation_summary(epoch, s_val_loss, s_val_metrics, t_val_loss, t_val_metrics)
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            if self.early_stopping is not None:
                self.early_stopping(t_val_metrics["accuracy"], self.model)
                if self.early_stopping.early_stop:
                    print("Early stopping triggered...")
                    break

        print("\n[Results Summary]")
        print(f"Total training time: {format_time(time.perf_counter() - total_start)}")
        title = "Final Model"
        
        if self.early_stopping is not None:
            self.early_stopping.load_best_model(self.model, self.device)
            print("Loaded best model.")
            title = "Best Model"
        
        self._evaluate_and_log(self.source_valoader, f"{title} Source Validation")
        self._evaluate_and_log(self.source_testloader, f"{title} Source Test")
        self._evaluate_and_log(self.target_valoader, f"{title} Target Validation")
        self._evaluate_and_log(self.target_testloader, f"{title} Target Test")

    def train_one_epoch(self, epoch=None):
        source_iter = iter(self.source_trainloader)
        target_iter = iter(self.target_trainloader)
        num_steps = max(len(self.source_trainloader), len(self.target_trainloader))
        self.model.train()
        
        for name in ("enc_1", "enc_2", "enc_3", "enc_4"):
            getattr(self.model, name).eval()

        totals = {"loss": 0.0, "source_loss": 0.0, "target_loss": 0.0,
                  "content_loss": 0.0, "style_loss": 0.0}
        
        all_labels, all_preds = [], []
        desc = "Training" if epoch is None else f"Training {epoch + 1}/{self.epochs}"
        
        for _ in tqdm(range(num_steps), desc=desc, leave=False):
            
            (source_x, source_label), source_iter = self._next_batch(source_iter, self.source_trainloader)
            (target_x, target_label), target_iter = self._next_batch(target_iter, self.target_trainloader)
            
            source_x = source_x.to(self.device)
            source_label = source_label.to(self.device).long()
            target_x = target_x.to(self.device)
            target_label = target_label.to(self.device).long()
            target_style_x = self._match_target_batch(source_x, target_x)
            source_style_x = self._match_target_batch(target_x, source_x)
            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                output_st = self.model(content=source_x, style=target_style_x, content_labels=source_label)
                output_ts = self.model(content=target_x, style=source_style_x, content_labels=target_label)
                z_s, z_st = output_st["logits_original"], output_st["logits_stylized"]
                z_t, z_ts = output_ts["logits_original"], output_ts["logits_stylized"]

                source_logits = torch.cat((z_s, z_st), dim=0)
                source_labels = torch.cat((source_label, source_label), dim=0)
                target_logits = torch.cat((z_ts, z_t), dim=0)
                target_labels = torch.cat((target_label, target_label), dim=0)

                loss_s = F.cross_entropy(source_logits, source_labels)
                loss_t = F.cross_entropy(target_logits, target_labels)

                content_loss = output_st["content_loss"] + output_ts["content_loss"]
                style_loss = output_st["style_loss"] + output_ts["style_loss"]
                loss = (self.cls_weight * (loss_s + loss_t) + self.content_weight * content_loss
                        + self.style_weight * style_loss)

            if self.use_amp:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            totals["loss"] += loss.item()
            totals["source_loss"] += loss_s.item()
            totals["target_loss"] += loss_t.item()
            totals["content_loss"] += content_loss.item()
            totals["style_loss"] += style_loss.item()
            logits = torch.cat((source_logits, target_logits), dim=0)
            labels = torch.cat((source_labels, target_labels), dim=0)
            all_preds.extend(logits.argmax(dim=1).detach().cpu().numpy())
            all_labels.extend(labels.detach().cpu().numpy())

        metrics = compute_metrics(all_labels, all_preds)
        metrics.update({key: value / num_steps for key, value in totals.items() if key != "loss"})
        metrics["cls_loss"] = metrics["source_loss"] + metrics["target_loss"]

        return totals["loss"] / num_steps, metrics

    def evaluate(self, data_loader, loader_name="Evaluating..."):
        self.model.eval()
        total_loss = 0.0
        all_labels, all_preds = [], []

        with torch.no_grad():
            for x, labels in tqdm(data_loader, desc=loader_name, leave=False):
                x = x.to(self.device)
                labels = labels.to(self.device).long()

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.model.classify(x)
                    loss = F.cross_entropy(outputs, labels)

                total_loss += loss.item()
                all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        return total_loss / len(data_loader), compute_metrics(all_labels, all_preds)

    def _evaluate_and_log(self, data_loader, title):
        loss, metrics = self.evaluate(data_loader, f"{title} Evaluating...")
        print(f"[{title}] {self._metric_row(loss, metrics)}")

    @staticmethod
    def _metric_row(loss, metrics):
        return f"Loss: {loss:.4f}, Acc: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}"

    def _print_train_summary(self, epoch, loss, metrics):
        print(f"\n[Epoch {epoch + 1}] [Train]: {self._metric_row(loss, metrics)}")
        print(f"  Source CE: {metrics['source_loss']:.4f}, Target CE: {metrics['target_loss']:.4f}, "
              f"Content Loss: {metrics['content_loss']:.4f}, Style Loss: {metrics['style_loss']:.4f}")

    def _print_validation_summary(self, epoch, source_loss, source_metrics, target_loss, target_metrics):
        print(f"[Epoch {epoch + 1}] [Source Val]: {self._metric_row(source_loss, source_metrics)} | "
              f"[Target Val]: {self._metric_row(target_loss, target_metrics)}")
