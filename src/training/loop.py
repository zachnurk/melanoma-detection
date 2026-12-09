"""The training loop: one epoch, and one full stage with checkpointing."""
import torch

from training.metrics import macro_f1, predict


def train_one_epoch(model, train_loader, loss_function, optimizer, compute_device):
    """Trains on every training batch once. Returns the average loss per image."""
    model.train()
    summed_loss_over_images = 0.0
    for image_batch, label_batch in train_loader:
        image_batch, label_batch = image_batch.to(compute_device), label_batch.to(compute_device)
        optimizer.zero_grad()
        batch_loss = loss_function(model(image_batch), label_batch)
        batch_loss.backward()
        optimizer.step()
        summed_loss_over_images += batch_loss.item() * len(label_batch)
    return summed_loss_over_images / len(train_loader.dataset)


# Proposal, Possible Challenges 3 (overfitting): keep the best checkpoint.
# Not done yet: stop early after several epochs without improvement.
def run_stage(stage_name, stage_epoch_count, learning_rate, model, loader_by_split, loss_function, compute_device,
              best_model_path, best_val_macro_f1, epoch_history):
    """Trains whatever layers are currently unfrozen for stage_epoch_count epochs.

    Saves a checkpoint whenever validation macro-F1 beats best_val_macro_f1.
    Appends one row per epoch to epoch_history and returns the new best score.
    """
    trainable_parameters = [model_parameter for model_parameter in model.parameters() if model_parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=learning_rate)

    for stage_epoch in range(1, stage_epoch_count + 1):
        train_loss = train_one_epoch(model, loader_by_split["train"], loss_function, optimizer, compute_device)
        val_macro_f1 = macro_f1(*predict(model, loader_by_split["val"], compute_device))
        epoch_history.append({
            "stage": stage_name,
            "epoch": stage_epoch,
            "train_loss": train_loss,
            "val_macro_f1": val_macro_f1,
        })
        print(f"{stage_name} epoch {stage_epoch}: "
              f"train_loss {train_loss:.4f}  val_macro_f1 {val_macro_f1:.4f}", flush=True)
        if val_macro_f1 > best_val_macro_f1:
            best_val_macro_f1 = val_macro_f1
            torch.save(model.state_dict(), best_model_path)
    return best_val_macro_f1
