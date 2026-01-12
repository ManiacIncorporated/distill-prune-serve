"""
Sequence-level knowledge distillation Modal function.

Teacher generates complete responses, student learns to match them.
Also known as "offline" or "teacher-generated" distillation.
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
def sequence_level_distill(
    student_model_id: str,
    teacher_model_id: str,
    output_name: str,
    dataset_name: str = "HuggingFaceFW/fineweb-edu",
    num_train_samples: int = 50000,
    num_val_samples: int = 1000,
    prompt_length: int = 512,
    max_new_tokens: int = 1024,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 8,
    num_epochs: int = 1,
    learning_rate: float = 1e-5,
    warmup_steps: int = 100,
    weight_decay: float = 0.01,
    distill_loss: Literal["forward_kl", "reverse_kl", "js", "combined_kl"] = "forward_kl",
    temperature: float = 1.0,
    distillation_loss_ratio: float = 0.9,
    teacher_temperature: float = 0.7,
    include_prompt_loss: bool = False,
    use_liger: bool = True,
    use_schedule_free: bool = True,
    save_every_n_steps: int = 500,
    generate_batch_size: int = 8,
) -> dict:
    """
    Run sequence-level knowledge distillation.
    
    The teacher generates complete responses to prompts, then the student
    learns to match both the teacher's hard targets (text) and soft targets
    (logits). This is useful when the teacher is significantly better.
    
    Args:
        student_model_id: HuggingFace model ID for student
        teacher_model_id: HuggingFace model ID for teacher
        output_name: Name for output directory
        dataset_name: Dataset for prompts
        num_train_samples: Number of training samples
        num_val_samples: Number of validation samples
        prompt_length: Length of prompts to extract
        max_new_tokens: Max tokens for teacher to generate
        batch_size: Per-device batch size for training
        gradient_accumulation_steps: Gradient accumulation steps
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        warmup_steps: Warmup steps
        weight_decay: Weight decay
        distill_loss: Distillation loss function
        temperature: Distillation temperature
        distillation_loss_ratio: Weight of distillation vs CE loss
        teacher_temperature: Temperature for teacher generation
        include_prompt_loss: Include loss on prompt tokens
        use_liger: Use Liger kernel
        use_schedule_free: Use schedule-free optimizer
        save_every_n_steps: Checkpoint frequency
        generate_batch_size: Batch size for teacher generation
        
    Returns:
        Dict with output path and training metrics
    """
    import os
    import torch
    import lightning as L
    from lightning.pytorch.callbacks import ModelCheckpoint
    from lightning.pytorch.strategies import FSDPStrategy
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from torch.utils.data import Dataset, DataLoader
    from datasets import load_dataset
    from tqdm import tqdm
    
    from chisel.distillation import DistillTrainingConfig, get_distill_loss
    from chisel.optimizers.adamw_schedulefree import AdamWScheduleFree
    
    logger.info(f"Starting sequence-level distillation")
    logger.info(f"Student: {student_model_id}, Teacher: {teacher_model_id}")
    
    # Create config
    config = DistillTrainingConfig(
        enable_distill=True,
        teacher_model_path=teacher_model_id,
        temperature=temperature,
        distillation_loss_ratio=distillation_loss_ratio,
        distill_loss=distill_loss,
        sample_method="sequence-level",
        max_new_tokens=max_new_tokens,
        sample_temperature=teacher_temperature,
        include_prompt_loss=include_prompt_loss,
    )
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(teacher_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load teacher for generation
    logger.info("Loading teacher model for generation...")
    teacher_model = AutoModelForCausalLM.from_pretrained(
        teacher_model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    teacher_model.eval()
    
    # Load dataset and extract prompts
    logger.info("Loading dataset and extracting prompts...")
    raw_dataset = load_dataset(dataset_name, split="train", streaming=True)
    
    prompts = []
    for i, sample in enumerate(raw_dataset):
        if i >= num_train_samples + num_val_samples:
            break
        text = sample.get("text", sample.get("content", ""))
        tokens = tokenizer.encode(text, truncation=True, max_length=prompt_length)
        if len(tokens) >= prompt_length // 2:  # Ensure meaningful prompt
            prompts.append(tokens[:prompt_length])
    
    logger.info(f"Extracted {len(prompts)} prompts")
    
    # Generate teacher responses
    logger.info("Generating teacher responses...")
    teacher_responses = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(prompts), generate_batch_size), desc="Teacher generation"):
            batch_prompts = prompts[i:i + generate_batch_size]
            
            # Pad prompts
            max_len = max(len(p) for p in batch_prompts)
            padded = [
                [tokenizer.pad_token_id] * (max_len - len(p)) + p 
                for p in batch_prompts
            ]
            input_ids = torch.tensor(padded, device=teacher_model.device)
            attention_mask = (input_ids != tokenizer.pad_token_id).long()
            
            outputs = teacher_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=teacher_temperature,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            
            for j, output in enumerate(outputs):
                prompt_len = len(batch_prompts[j])
                teacher_responses.append({
                    "prompt": batch_prompts[j],
                    "response": output[max_len:].tolist(),  # Just the generated part
                    "full_sequence": output.tolist(),
                })
    
    # Free teacher memory for training
    del teacher_model
    torch.cuda.empty_cache()
    
    # Create dataset from teacher responses
    class TeacherResponseDataset(Dataset):
        def __init__(self, responses, tokenizer, include_prompt_loss):
            self.responses = responses
            self.tokenizer = tokenizer
            self.include_prompt_loss = include_prompt_loss
            
        def __len__(self):
            return len(self.responses)
        
        def __getitem__(self, idx):
            item = self.responses[idx]
            full_seq = item["full_sequence"]
            prompt_len = len(item["prompt"])
            
            input_ids = torch.tensor(full_seq)
            labels = input_ids.clone()
            
            if not self.include_prompt_loss:
                # Mask prompt tokens
                labels[:prompt_len] = -100
            
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
            
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels,
                "prompt_len": prompt_len,
            }
    
    def collate_fn(batch):
        max_len = max(item["input_ids"].size(0) for item in batch)
        
        input_ids = torch.stack([
            torch.nn.functional.pad(
                item["input_ids"], 
                (0, max_len - item["input_ids"].size(0)),
                value=tokenizer.pad_token_id
            )
            for item in batch
        ])
        
        attention_mask = torch.stack([
            torch.nn.functional.pad(
                item["attention_mask"],
                (0, max_len - item["attention_mask"].size(0)),
                value=0
            )
            for item in batch
        ])
        
        labels = torch.stack([
            torch.nn.functional.pad(
                item["labels"],
                (0, max_len - item["labels"].size(0)),
                value=-100
            )
            for item in batch
        ])
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
    
    train_dataset = TeacherResponseDataset(
        teacher_responses[:num_train_samples],
        tokenizer,
        include_prompt_loss,
    )
    val_dataset = TeacherResponseDataset(
        teacher_responses[num_train_samples:num_train_samples + num_val_samples],
        tokenizer,
        include_prompt_loss,
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
    )
    
    # Load student and fresh teacher for training
    logger.info("Loading models for training...")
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
    
    loss_fn = get_distill_loss(
        distill_loss,
        use_liger=use_liger,
        **config.distill_loss_kwargs,
    )
    
    # Lightning module
    class SeqLevelDistillModule(L.LightningModule):
        def __init__(self):
            super().__init__()
            self.student = student_model
            self.teacher = teacher_model
            self.loss_fn = loss_fn
            self.config = config
            self.use_schedule_free = use_schedule_free
            
        def forward(self, input_ids, attention_mask=None):
            return self.student(input_ids, attention_mask=attention_mask)
        
        def training_step(self, batch, batch_idx):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]
            
            student_outputs = self.student(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            
            with torch.no_grad():
                teacher_outputs = self.teacher(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
            
            distill_loss = self.loss_fn(
                gt_token_ids=labels,
                logits_or_hidden_states=student_outputs.logits,
                teacher_logits_or_hidden_states=teacher_outputs.logits,
                temperature=self.config.temperature,
            )
            
            ce_loss = torch.nn.functional.cross_entropy(
                student_outputs.logits[:, :-1].reshape(-1, student_outputs.logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            
            alpha = self.config.distillation_loss_ratio
            loss = alpha * distill_loss + (1 - alpha) * ce_loss
            
            self.log("train/loss", loss, prog_bar=True)
            self.log("train/distill_loss", distill_loss)
            self.log("train/ce_loss", ce_loss)
            
            return loss
        
        def validation_step(self, batch, batch_idx):
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            labels = batch["labels"]
            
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
    
    module = SeqLevelDistillModule()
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
        "num_train_samples": num_train_samples,
        "num_teacher_responses": len(teacher_responses),
        "num_epochs": num_epochs,
        "final_train_loss": float(trainer.callback_metrics.get("train/loss", 0)),
        "final_val_loss": float(trainer.callback_metrics.get("val/distill_loss", 0)),
    }
    
    logger.info(f"Sequence-level distillation complete")
    return result
