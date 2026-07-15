from __future__ import annotations

import math
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import ResolvedConfig
from ..data.schema import EvalInputReviewRow, load_eval_input_review_rows
from .metrics import compute_detector_metrics
from .xlmr_model import DETECTOR_ID_TO_LABEL, DETECTOR_LABEL_TO_ID, load_xlmr_detector_components


@dataclass(frozen=True, slots=True)
class DetectorExample:
    review_id: str
    text: str
    label: str
    label_id: int
    split: str
    language: str
    domain: str
    sentiment: str | None
    source: str | None
    metadata_json: str | None
    source_human_review_id: str | None
    generator_backend: str | None
    prompt_name: str | None
    prompt_version: str | None


@dataclass(frozen=True, slots=True)
class TokenizedDetectorSplit:
    examples: tuple[DetectorExample, ...]
    encodings: dict[str, list[Any]]

    @property
    def label_ids(self) -> tuple[int, ...]:
        return tuple(example.label_id for example in self.examples)


@dataclass(frozen=True, slots=True)
class PreparedDetectorDatasets:
    train: TokenizedDetectorSplit
    validation: TokenizedDetectorSplit
    test: TokenizedDetectorSplit
    validation_strategy: str


@dataclass(frozen=True, slots=True)
class DetectorPrediction:
    example: DetectorExample
    pred_label: str
    pred_label_id: int
    prob_human: float
    prob_generated: float


@dataclass(frozen=True, slots=True)
class DetectorRunResult:
    predictions: tuple[DetectorPrediction, ...]
    metrics: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _TrainValidationExamples:
    train_examples: tuple[DetectorExample, ...]
    validation_examples: tuple[DetectorExample, ...]
    strategy: str


class _TorchDetectorDataset:
    def __init__(self, split: TokenizedDetectorSplit) -> None:
        self._split = split

    def __len__(self) -> int:
        return len(self._split.examples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = {key: values[index] for key, values in self._split.encodings.items()}
        item["labels"] = self._split.examples[index].label_id
        return item


def detector_label_to_id(label: str) -> int:
    normalized = label.strip().casefold()
    for expected_label, label_id in DETECTOR_LABEL_TO_ID.items():
        if normalized == expected_label:
            return label_id
    raise ValueError(
        f"Unsupported detector label {label!r}. Expected one of: {', '.join(sorted(DETECTOR_LABEL_TO_ID))}."
    )


def prepare_detector_datasets(
    *,
    detector_train_path: Path,
    detector_test_path: Path,
    tokenizer: Any,
    max_length: int,
    validation_fraction: float,
    seed: int,
) -> PreparedDetectorDatasets:
    train_examples = load_detector_examples(detector_train_path, expected_split="train")
    test_examples = load_detector_examples(detector_test_path, expected_split="test")
    if not train_examples:
        raise ValueError(f"detector_train is empty: {detector_train_path}")
    if not test_examples:
        raise ValueError(f"detector_test is empty: {detector_test_path}")

    train_validation_examples = split_detector_train_validation(
        train_examples,
        validation_fraction=validation_fraction,
        seed=seed,
    )

    return PreparedDetectorDatasets(
        train=_tokenize_detector_examples(train_validation_examples.train_examples, tokenizer, max_length=max_length),
        validation=_tokenize_detector_examples(
            train_validation_examples.validation_examples,
            tokenizer,
            max_length=max_length,
        ),
        test=_tokenize_detector_examples(test_examples, tokenizer, max_length=max_length),
        validation_strategy=train_validation_examples.strategy,
    )


def load_detector_examples(path: Path, *, expected_split: str) -> tuple[DetectorExample, ...]:
    rows = load_eval_input_review_rows(
        path,
        expected_split=expected_split,
        expected_labels=tuple(DETECTOR_LABEL_TO_ID.keys()),
    )
    return tuple(_eval_row_to_detector_example(row) for row in rows)


def split_detector_train_validation(
    train_examples: Sequence[DetectorExample],
    *,
    validation_fraction: float,
    seed: int,
) -> _TrainValidationExamples:
    if not train_examples:
        raise ValueError("detector_train must contain at least one row")
    if not 0.0 <= validation_fraction < 1.0:
        raise ValueError(f"detector_validation_fraction must be in [0, 1); got {validation_fraction}")

    example_tuple = tuple(train_examples)
    label_ids = {example.label_id for example in example_tuple}
    if label_ids != set(DETECTOR_LABEL_TO_ID.values()):
        raise ValueError(
            "detector_train must contain both 'human' and 'generated' labels for XLM-R training."
        )

    if len(example_tuple) == 1:
        return _TrainValidationExamples(
            train_examples=example_tuple,
            validation_examples=example_tuple,
            strategy="single_example_shared_with_validation",
        )

    label_to_indices = _label_to_indices(example_tuple)
    target_validation_count = _target_validation_count(len(example_tuple), validation_fraction)

    if _supports_disjoint_stratified_validation(label_to_indices, target_validation_count):
        validation_examples = _select_validation_examples(
            example_tuple,
            label_to_indices=label_to_indices,
            target_validation_count=target_validation_count,
            seed=seed,
        )
        validation_ids = {example.review_id for example in validation_examples}
        disjoint_train_examples = tuple(example for example in example_tuple if example.review_id not in validation_ids)
        if disjoint_train_examples and {example.label_id for example in disjoint_train_examples} == label_ids:
            return _TrainValidationExamples(
                train_examples=disjoint_train_examples,
                validation_examples=validation_examples,
                strategy="stratified_disjoint",
            )

    return _TrainValidationExamples(
        train_examples=example_tuple,
        validation_examples=_select_validation_examples(
            example_tuple,
            label_to_indices=label_to_indices,
            target_validation_count=target_validation_count,
            seed=seed,
        ),
        strategy="shared_train_validation_fallback",
    )


def train_detector(
    *,
    config: ResolvedConfig,
    detector_train_path: Path,
    detector_test_path: Path,
    work_dir: Path,
    logger: Any,
) -> DetectorRunResult:
    if config.detector_max_length <= 0:
        raise ValueError("detector_max_length must be positive")
    if config.detector_num_train_epochs <= 0:
        raise ValueError("detector_num_train_epochs must be positive")
    if config.detector_learning_rate <= 0:
        raise ValueError("detector_learning_rate must be positive")
    if config.detector_train_batch_size <= 0:
        raise ValueError("detector_train_batch_size must be positive")
    if config.detector_eval_batch_size <= 0:
        raise ValueError("detector_eval_batch_size must be positive")
    if config.detector_weight_decay < 0:
        raise ValueError("detector_weight_decay must be non-negative")
    if not 0.0 <= config.detector_validation_fraction < 1.0:
        raise ValueError("detector_validation_fraction must be in [0, 1)")
    if not 0.0 <= config.detector_warmup_ratio < 1.0:
        raise ValueError("detector_warmup_ratio must be in [0, 1)")
    if config.detector_gradient_accumulation_steps <= 0:
        raise ValueError("detector_gradient_accumulation_steps must be positive")

    torch = _require_torch()
    _seed_everything(config.seed, torch)

    tokenizer, model = load_xlmr_detector_components(config.detector_model_name_or_path)
    prepared = prepare_detector_datasets(
        detector_train_path=detector_train_path,
        detector_test_path=detector_test_path,
        tokenizer=tokenizer,
        max_length=config.detector_max_length,
        validation_fraction=config.detector_validation_fraction,
        seed=config.seed,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    logger.info(
        "Detector stage: training %s on %s with %d train rows, %d validation rows, %d test rows",
        config.detector_model_name_or_path,
        device,
        len(prepared.train.examples),
        len(prepared.validation.examples),
        len(prepared.test.examples),
    )
    logger.info("Detector stage: validation strategy=%s", prepared.validation_strategy)

    train_dataset = _TorchDetectorDataset(prepared.train)
    validation_dataset = _TorchDetectorDataset(prepared.validation)
    test_dataset = _TorchDetectorDataset(prepared.test)

    train_loader = _build_data_loader(
        dataset=train_dataset,
        tokenizer=tokenizer,
        batch_size=config.detector_train_batch_size,
        shuffle=True,
        seed=config.seed,
        torch_module=torch,
    )
    validation_loader = _build_data_loader(
        dataset=validation_dataset,
        tokenizer=tokenizer,
        batch_size=config.detector_eval_batch_size,
        shuffle=False,
        seed=config.seed,
        torch_module=torch,
    )
    test_loader = _build_data_loader(
        dataset=test_dataset,
        tokenizer=tokenizer,
        batch_size=config.detector_eval_batch_size,
        shuffle=False,
        seed=config.seed,
        torch_module=torch,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.detector_learning_rate,
        weight_decay=config.detector_weight_decay,
    )
    total_optimizer_steps = _optimizer_step_count(
        num_batches=len(train_loader),
        gradient_accumulation_steps=config.detector_gradient_accumulation_steps,
        num_epochs=config.detector_num_train_epochs,
    )
    scheduler = _build_linear_warmup_scheduler(
        optimizer,
        total_optimizer_steps=total_optimizer_steps,
        warmup_ratio=config.detector_warmup_ratio,
        torch_module=torch,
    )

    best_validation_loss: float | None = None

    with tempfile.TemporaryDirectory(prefix="detector_training_", dir=str(work_dir)) as tempdir:
        best_state_path = Path(tempdir) / "best_model.pt"

        for epoch_index in range(config.detector_num_train_epochs):
            train_loss = _run_training_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                gradient_accumulation_steps=config.detector_gradient_accumulation_steps,
                torch_module=torch,
            )
            validation_loss, _, _ = _run_inference(
                model=model,
                data_loader=validation_loader,
                device=device,
                torch_module=torch,
            )
            logger.info(
                "Detector stage: epoch %d/%d train_loss=%.6f validation_loss=%.6f",
                epoch_index + 1,
                config.detector_num_train_epochs,
                train_loss,
                validation_loss,
            )
            if best_validation_loss is None or validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                torch.save(model.state_dict(), best_state_path)

        if not best_state_path.exists():
            raise RuntimeError("Detector training did not produce a best-model checkpoint")

        model.load_state_dict(torch.load(best_state_path, map_location=device))

    test_loss, test_probabilities, test_pred_label_ids = _run_inference(
        model=model,
        data_loader=test_loader,
        device=device,
        torch_module=torch,
    )
    logger.info("Detector stage: finished test inference with loss %.6f", test_loss)

    predictions = tuple(
        DetectorPrediction(
            example=example,
            pred_label=DETECTOR_ID_TO_LABEL[pred_label_id],
            pred_label_id=pred_label_id,
            prob_human=float(probabilities[DETECTOR_LABEL_TO_ID["human"]]),
            prob_generated=float(probabilities[DETECTOR_LABEL_TO_ID["generated"]]),
        )
        for example, probabilities, pred_label_id in zip(
            prepared.test.examples,
            test_probabilities,
            test_pred_label_ids,
        )
    )

    metrics = compute_detector_metrics(
        true_label_ids=prepared.test.label_ids,
        pred_label_ids=test_pred_label_ids,
        prob_generated=[prediction.prob_generated for prediction in predictions],
    )
    metrics.update(
        {
            "model_name_or_path": config.detector_model_name_or_path,
            "device": str(device),
            "validation_strategy": prepared.validation_strategy,
            "validation_row_count": len(prepared.validation.examples),
            "best_validation_loss": best_validation_loss,
            "test_loss": test_loss,
        }
    )
    return DetectorRunResult(predictions=predictions, metrics=metrics)


def _eval_row_to_detector_example(row: EvalInputReviewRow) -> DetectorExample:
    return DetectorExample(
        review_id=row.review_id,
        text=row.text,
        label=row.label,
        label_id=detector_label_to_id(row.label),
        split=row.split,
        language=row.language,
        domain=row.domain,
        sentiment=row.sentiment,
        source=row.source,
        metadata_json=row.metadata_json,
        source_human_review_id=row.source_human_review_id,
        generator_backend=row.generator_backend,
        prompt_name=row.prompt_name,
        prompt_version=row.prompt_version,
    )


def _tokenize_detector_examples(
    examples: Sequence[DetectorExample],
    tokenizer: Any,
    *,
    max_length: int,
) -> TokenizedDetectorSplit:
    if not examples:
        raise ValueError("detector tokenization requires at least one example")

    tokenized = tokenizer(
        [example.text for example in examples],
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    if not isinstance(tokenized, Mapping):
        raise ValueError("detector tokenizer must return a mapping of encoded fields")

    encodings: dict[str, list[Any]] = {}
    expected_count = len(examples)
    for key, values in tokenized.items():
        value_list = list(values)
        if len(value_list) != expected_count:
            raise ValueError(
                f"detector tokenizer returned {len(value_list)} values for {key!r}; expected {expected_count}"
            )
        encodings[str(key)] = value_list

    return TokenizedDetectorSplit(examples=tuple(examples), encodings=encodings)


def _target_validation_count(total_count: int, validation_fraction: float) -> int:
    if total_count <= 1:
        return total_count
    if validation_fraction <= 0.0:
        return 1
    raw_count = int(round(total_count * validation_fraction))
    return max(1, min(raw_count, total_count - 1))


def _label_to_indices(examples: Sequence[DetectorExample]) -> dict[int, list[int]]:
    mapping: dict[int, list[int]] = {}
    for index, example in enumerate(examples):
        mapping.setdefault(example.label_id, []).append(index)
    return mapping


def _supports_disjoint_stratified_validation(
    label_to_indices: Mapping[int, Sequence[int]],
    target_validation_count: int,
) -> bool:
    if target_validation_count < len(label_to_indices):
        return False
    return all(len(indices) >= 2 for indices in label_to_indices.values())


def _select_validation_examples(
    examples: Sequence[DetectorExample],
    *,
    label_to_indices: Mapping[int, Sequence[int]],
    target_validation_count: int,
    seed: int,
) -> tuple[DetectorExample, ...]:
    if target_validation_count <= 0:
        raise ValueError("target_validation_count must be positive")

    rng = random.Random(seed)
    required_count = min(len(examples), max(target_validation_count, len(label_to_indices)))
    chosen_indices: list[int] = []

    for label_id in sorted(label_to_indices):
        candidate_indices = sorted(label_to_indices[label_id])
        rng.shuffle(candidate_indices)
        chosen_indices.append(candidate_indices[0])

    remaining_indices = [index for index in range(len(examples)) if index not in set(chosen_indices)]
    rng.shuffle(remaining_indices)
    chosen_indices.extend(remaining_indices[: max(0, required_count - len(chosen_indices))])
    unique_sorted_indices = sorted(dict.fromkeys(chosen_indices))
    return tuple(examples[index] for index in unique_sorted_indices)


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - depends on environment.
        raise RuntimeError("Detector stage requires the 'torch' package to train the XLM-R classifier.") from exc
    return torch


def _seed_everything(seed: int, torch_module: Any) -> None:
    random.seed(seed)
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)


def _build_data_loader(
    *,
    dataset: _TorchDetectorDataset,
    tokenizer: Any,
    batch_size: int,
    shuffle: bool,
    seed: int,
    torch_module: Any,
) -> Any:
    generator = None
    if shuffle:
        generator = torch_module.Generator()
        generator.manual_seed(seed)

    def collate_batch(rows: list[dict[str, Any]]) -> dict[str, Any]:
        feature_rows = [{key: value for key, value in row.items() if key != "labels"} for row in rows]
        labels = [int(row["labels"]) for row in rows]
        batch = tokenizer.pad(feature_rows, padding=True, return_tensors="pt")
        batch["labels"] = torch_module.tensor(labels, dtype=torch_module.long)
        return batch

    return torch_module.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_batch,
        generator=generator,
    )


def _optimizer_step_count(*, num_batches: int, gradient_accumulation_steps: int, num_epochs: int) -> int:
    return max(1, math.ceil(num_batches / gradient_accumulation_steps) * num_epochs)


def _build_linear_warmup_scheduler(
    optimizer: Any,
    *,
    total_optimizer_steps: int,
    warmup_ratio: float,
    torch_module: Any,
) -> Any:
    warmup_steps = int(total_optimizer_steps * warmup_ratio)

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step + 1) / float(max(1, warmup_steps))
        decay_steps = max(1, total_optimizer_steps - warmup_steps)
        progress = max(0.0, float(current_step - warmup_steps) / float(decay_steps))
        return max(0.0, 1.0 - progress)

    return torch_module.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _run_training_epoch(
    *,
    model: Any,
    train_loader: Any,
    optimizer: Any,
    scheduler: Any,
    device: Any,
    gradient_accumulation_steps: int,
    torch_module: Any,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    batch_count = 0

    for step_index, batch in enumerate(train_loader, start=1):
        batch = {key: value.to(device) for key, value in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        if loss is None:
            raise RuntimeError("Detector model returned no training loss")

        total_loss += float(loss.detach().cpu().item())
        batch_count += 1

        (loss / gradient_accumulation_steps).backward()

        if step_index % gradient_accumulation_steps == 0 or step_index == len(train_loader):
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / max(1, batch_count)


def _run_inference(
    *,
    model: Any,
    data_loader: Any,
    device: Any,
    torch_module: Any,
) -> tuple[float, list[list[float]], list[int]]:
    model.eval()
    total_loss = 0.0
    batch_count = 0
    probabilities: list[list[float]] = []
    pred_label_ids: list[int] = []

    with torch_module.no_grad():
        for batch in data_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            if loss is None:
                raise RuntimeError("Detector model returned no evaluation loss")

            total_loss += float(loss.detach().cpu().item())
            batch_count += 1

            logits = outputs.logits.detach().cpu()
            batch_probabilities = torch_module.softmax(logits, dim=-1).tolist()
            probabilities.extend(batch_probabilities)
            pred_label_ids.extend(
                int(label_id)
                for label_id in torch_module.argmax(logits, dim=-1).tolist()
            )

    return total_loss / max(1, batch_count), probabilities, pred_label_ids
