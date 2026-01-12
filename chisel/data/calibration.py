"""
Calibration data loaders for one-shot compression.

Provides utilities to load and tokenize calibration data from HuggingFace datasets
for use in pruning and quantization algorithms.
"""
from abc import ABC, abstractmethod
from typing import List, Optional

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizer


# Common dataset configurations
DATASET_CONFIGS = {
    "c4": {
        "dataset": "allenai/c4",
        "split": "train",
        "field": "text",
        "dir": "en",
    },
    "wikitext": {
        "dataset": "Salesforce/wikitext",
        "split": "train", 
        "field": "text",
        "dir": "wikitext-103-raw-v1",
    },
    "cnn_dailymail": {
        "dataset": "abisee/cnn_dailymail",
        "split": "train",
        "field": "article",
        "dir": "1.0.0",
    },
}


class CalibrationDataLoader(ABC):
    """Abstract base class for calibration data loaders."""
    
    def __init__(
        self,
        nsamples: int,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int,
        padding: bool = False,
        truncation: bool = True,
        add_special_tokens: bool = False,
        **kwargs,
    ):
        self.nsamples = nsamples
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.padding = padding
        self.truncation = truncation
        self.add_special_tokens = add_special_tokens
    
    @abstractmethod
    def _get_calibration_data(self) -> List[str]:
        """Load raw text data for calibration."""
        pass
    
    def get_tokenized_calibration(self) -> Dataset:
        """Get tokenized calibration dataset."""
        calibration_data = self._get_calibration_data()
        
        assert isinstance(calibration_data, list), "Calibration data must be a list of strings"
        assert len(calibration_data) == self.nsamples, (
            f"Expected {self.nsamples} samples, got {len(calibration_data)}"
        )
        
        tokenized = self.tokenizer.batch_encode_plus(
            calibration_data,
            padding=self.padding,
            truncation=self.truncation,
            max_length=self.max_seq_length,
            add_special_tokens=self.add_special_tokens,
        )
        
        return Dataset.from_dict(tokenized)


class HFCalibrationDataLoader(CalibrationDataLoader):
    """Load calibration data from HuggingFace datasets."""
    
    def __init__(
        self,
        nsamples: int,
        tokenizer: PreTrainedTokenizer,
        max_seq_length: int,
        dataset: str = "allenai/c4",
        data_split: str = "train",
        data_field: str = "text",
        data_dir: Optional[str] = "en",
        padding: bool = False,
        truncation: bool = True,
        add_special_tokens: bool = False,
        min_length: int = 0,
        **kwargs,
    ):
        super().__init__(
            nsamples=nsamples,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            padding=padding,
            truncation=truncation,
            add_special_tokens=add_special_tokens,
            **kwargs,
        )
        self.dataset = dataset
        self.data_split = data_split
        self.data_field = data_field
        self.data_dir = data_dir
        self.min_length = min_length
    
    def _get_calibration_data(self) -> List[str]:
        """Load text data from HuggingFace dataset."""
        # Load with streaming to avoid downloading full dataset
        if self.data_dir:
            ds = load_dataset(
                self.dataset,
                self.data_dir,
                streaming=True,
                split=self.data_split,
            )
        else:
            ds = load_dataset(
                self.dataset,
                streaming=True,
                split=self.data_split,
            )
        
        # Extract text field
        text_data = []
        for item in ds:
            text = item[self.data_field]
            # Filter empty or too short samples
            if len(text) > self.min_length:
                text_data.append(text)
            if len(text_data) >= self.nsamples:
                break
        
        return text_data


def get_calibration_data(
    tokenizer: PreTrainedTokenizer,
    nsamples: int = 1024,
    max_seq_length: int = 2048,
    dataset: str = "allenai/c4",
    data_field: str = "text",
    data_dir: Optional[str] = "en",
    data_split: str = "train",
) -> Dataset:
    """
    Convenience function to get tokenized calibration data.
    
    Args:
        tokenizer: HuggingFace tokenizer
        nsamples: Number of calibration samples
        max_seq_length: Maximum sequence length
        dataset: HuggingFace dataset name
        data_field: Field containing text data
        data_dir: Dataset subdirectory (if applicable)
        data_split: Dataset split to use
        
    Returns:
        Tokenized HuggingFace Dataset
    """
    loader = HFCalibrationDataLoader(
        nsamples=nsamples,
        tokenizer=tokenizer,
        max_seq_length=max_seq_length,
        dataset=dataset,
        data_field=data_field,
        data_dir=data_dir,
        data_split=data_split,
    )
    return loader.get_tokenized_calibration()
