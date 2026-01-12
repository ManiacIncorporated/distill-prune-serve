"""
On-policy knowledge distillation Modal function.

Student generates tokens, teacher provides soft targets for those tokens.
This helps the student learn from its own distribution.
"""
import logging
from pathlib import Path
from typing import Optional, Literal

import modal

from modal_app import app, distill_image, compressed_volume

logger = logging.getLogger(__name__)


@app.function(
    image=distill_image,
    gpu=modal.gpu.H100(count=8),
    volumes={"/output": compressed_volume},
    timeout=60 * 60 * 24,  # 24 hours
    memory=65536,
)
def on_policy_distill(
    student_model_id: str,
    teacher_model_id: str,
    output_name: str,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    num_train_samples: int = 50000,
    num_val_samples: int = 1000,
    seq_length: int = 2048,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    num_epochs: int = 1,
    learning_rate: float = 1e-5,
    warmup_steps: int = 100,
    weight_decay: float = 0.01,
    distill_loss: Literal["forward_kl", "reverse_kl", "js", "combined_kl"] = "js",
    temperature: float = 1.0,
    distillation_loss_ratio: float = 0.9,
    sample_fraction: float = 0.5,
    sample_temperature: float = 0.8,
    max_new_tokens: int = 128,
    use_liger: bool = True,
    use_schedule_free: bool = True,
    save_every_n_steps: int = 500,
) -> dict:
    """
    Run on-policy knowledge distillation.
    
    The student generates tokens from its own distribution, then the teacher
    provides soft targets for those generated tokens. This helps the student
    learn to correct its own mistakes.
    
    Args:
        student_model_id: HuggingFace model ID for student
        teacher_model_id: HuggingFace model ID for teacher
        output_name: Name for output directory
        dataset_name: Dataset for prompts
        num_train_samples: Number of training samples
        num_val_samples: Number of validation samples
        seq_length: Sequence length
        batch_size: Per-device batch size
        gradient_accumulation_steps: Gradient accumulation steps
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        warmup_steps: Warmup steps
        weight_decay: Weight decay
        distill_loss: Distillation loss function
        temperature: Distillation temperature
        distillation_loss_ratio: Weight of distillation vs CE loss
        sample_fraction: Fraction of batches to use on-policy sampling
        sample_temperature: Temperature for student sampling
        max_new_tokens: Max tokens to generate per sample
        use_liger: Use Liger kernel
        use_schedule_free: Use schedule-free optimizer
        save_every_n_steps: Checkpoint frequency
        
    Returns:
        Dict with output path and training metrics
    """
    import os
    import random
    import torch
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.strategies import FSDPStrategy
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    from chisel.distillation import DistillTrainingConfig, get_distill_loss
    from chisel.data.calibration import get_calibration_dataloader
    from chisel.optimizers.adamw_schedulefree import AdamWScheduleFree
    
    logger.info(f"Starting on-policy distillation")
    logger.info(f"Student: {student_model_id}, Teacher: {teacher_model_id}")
    logger.info(f"Sample fraction: {sample_fraction}")
    
    # Create config
    config = DistillTrainingConfig(
        enable_distill=True,
        teacher_model_path=teacher_model_id,
        temperature=temperature,
        distillation_loss_ratio=distillation_loss_ratio,
        distill_loss=distill_loss,
        sample_method="on-policy",
        sample_fraction=sample_fraction,
        sample_temperature=sample_temperature,
        max_new_tokens=max_new_tokens,
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(student_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load models
    student_model = AutoModelForCausalLM.from_pretrained(
        student_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    
    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False
    
    # Get distillation loss function
    loss_fn = get_distill_loss(
        distill_loss,
        use_liger=use_liger,
        **config.distill_loss_kwargs,
    )
    
    # Create dataloaders
    train_loader = get_calibration_dataloader(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        num_samples=num_train_samples,
        seq_length=seq_length,
        batch_size=batch_size,
        shuffle=True,
    )
    
    val_loader = get_calibration_dataloader(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        num_samples=num_val_samples,
        seq_length=seq_length,
        batch_size=batch_size,
        shuffle=False,
    )
    
    # Create Lightning module with on-policy sampling
    class OnPolicyDistillModule(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.student = student_model
            self.teacher = teacher_model
            self.loss_fn = loss_fn
            self.config = config
            self.tokenizer = tokenizer
            self.use_schedule_free = use_schedule_free
            
        def forward(self, input_ids, attention_mask=None):
            return self.student(input_ids, attention_mask=attention_mask)
        
        def _on_policy_sample(self, batch):
            """Generate tokens using student, get teacher logits for those tokens."""
            input_ids = batch["input_ids"]
            
            # Use first half of sequence as prompt
            prompt_len = input_ids.size(1) // 2
            prompts = input_ids[:, :prompt_len]
            
            # Generate with student
            with torch.no_grad():
                self.student.eval()
                generated = self.student.generate(
                    prompts,
                    max_new_tokens=self.config.max_new_tokens,
                    temperature=self.config.sample_temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                self.student.train()
            
            # Create attention mask
            attention_mask = (generated != self.tokenizer.pad_token_id).long()
            
            # Get student logits for generated sequence
            student_outputs = self.student(
                input_ids=generated,
                attention_mask=attention_mask,
            )
            
            # Get teacher logits
            with torch.no_grad():
                teacher_outputs = self.teacher(
                    input_ids=generated,
                    attention_mask=attention_mask,
                )
            
            # Labels: only compute loss on generated tokens
            labels = generated.clone()
            labels[:, :prompt_len] = -100  # Ignore prompt tokens
            
            return student_outputs.logits, teacher_outputs.logits, labels
        
        def _supervised_sample(self, batch):
            """Standard supervised forward pass."""
            input_ids = batch["input_ids"]
            attention_mask = batch.get("attention_mask")
            
            student_outputs = self.student(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            with torch.no_grad():
                teacher_outputs = self.teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
            
            labels = batch.get("labels", input_ids)
            return student_outputs.logits, teacher_outputs.logits, labels
        
        def training_step(self, batch, batch_idx):
            # Decide whether to use on-policy sampling
            use_on_policy = random.random() < self.config.sample_fraction
            
            if use_on_policy:
                student_logits, teacher_logits, labels = self._on_policy_sample(batch)
            else:
                student_logits, teacher_logits, labels = self._supervised_sample(batch)
            
            # Compute distillation loss
            distill_loss = self.loss_fn(
                gt_token_ids=labels,
                logits_or_hidden_states=student_logits,
                teacher_logits_or_hidden_states=teacher_logits,
                temperature=self.config.temperature,
            )
            
            # CE loss
            ce_loss = torch.nn.functional.cross_entropy(
                student_logits[:, :-1].reshape(-1, student_logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            
            alpha = self.config.distillation_loss_ratio
            loss = alpha * distill_loss + (1 - alpha) * ce_loss
            
            self.log("train/loss", loss, prog_bar=True)
            self.log("train/distill_loss", distill_loss)
            self.log("train/ce_loss", ce_loss)
            self.log("train/on_policy", float(use_on_policy))
            
            return loss
        
        def validation_step(self, batch, batch_idx):
            input_ids = batch["input_ids"]
            attention_mask = batch.get("attention_mask")
            labels = batch.get("labels", input_ids)
            
            with torch.no_grad():
                student_outputs = self.student(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                teacher_outputs = self.teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                
                distill_loss = self.loss_fn(
                    gt_token_ids=labels,
                    logits_or_hidden_states=student_outputs.logits,
                    teacher_logits_or_hidden_states=teacher_outputs.logits,
                    temperature=self.config.temperature,
                    is_eval=True,
                )
            
            self.log("val/distill_loss", distill_loss, sync_dist=True)
            return distill_loss
        
        def configure_optimizers(self):
            if self.use_schedule_free:
                return AdamWScheduleFree(
                    self.student.parameters(),
                    lr=learning_rate,
                    weight_decay=weight_decay,
                    warmup_steps=warmup_steps,
                )
            return torch.optim.AdamW(
                self.student.parameters(),
                lr=learning_rate,
                weight_decay=weight_decay,
            )
        
        def on_train_epoch_start(self):
            if self.use_schedule_free:
                self.optimizers().train()
        
        def on_validation_epoch_start(self):
            if self.use_schedule_free:
                self.optimizers().eval()
    
    output_path = Path("/output") / output_name
    output_path.mkdir(parents=True, exist_ok=True)
    
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(output_path / "checkpoints"),
        filename="step-{step}",
        every_n_train_steps=save_every_n_steps,
        save_top_k=-1,
    )
    
    strategy = FSDPStrategy(
        sharding_strategy="FULL_SHARD",
        cpu_offload=False,
    )
    
    trainer = L.Trainer(
        max_epochs=num_epochs,
        accumulate_grad_batches=gradient_accumulation_steps,
        precision="bf16-mixed",
        strategy=strategy,
        callbacks=[checkpoint_callback],
        default_root_dir=str(output_path),
        log_every_n_steps=10,
    )
    
    module = OnPolicyDistillModule()
    trainer.fit(module, train_loader, val_loader)
    
    if module.use_schedule_free:
        module.optimizers().eval()
    
    module.student.save_pretrained(str(output_path / "final"))
    tokenizer.save_pretrained(str(output_path / "final"))
    
    compressed_volume.commit()
    
    result = {
        "output_path": str(output_path / "final"),
        "student_model_id": student_model_id,
        "teacher_model_id": teacher_model_id,
        "distill_loss": distill_loss,
        "sample_fraction": sample_fraction,
        "num_train_samples": num_train_samples,
        "num_epochs": num_epochs,
        "final_train_loss": float(trainer.callback_metrics.get("train/loss", 0)),
        "final_val_loss": float(trainer.callback_metrics.get("val/distill_loss", 0)),
    }
    
    logger.info(f"On-policy distillation complete")
    return result
