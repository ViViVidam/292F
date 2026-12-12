import logging
import os
import sys
import torch
import deepspeed
import transformers
from transformers import AutoTokenizer
from transformers import (
    HfArgumentParser,
    set_seed,
)
from datetime import timedelta
from tevatron.retriever.arguments import ModelArguments, DataArguments, \
    TevatronTrainingArguments as TrainingArguments
from trainer import TevatronTrainer
from data import HFTrainDataset, TrainDataset, TrainCollator
from repllama import DualRepLLaMAScaleDistill
from utils import replace_with_xformers_attention
logger = logging.getLogger(__name__)


def main():
    replace_with_xformers_attention()
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    if (os.path.exists(training_args.output_dir) and os.listdir(training_args.output_dir)):
        latest_checkpoint = transformers.trainer_utils.get_last_checkpoint(training_args.output_dir)
        if latest_checkpoint is not None:
            logger.info(f"Resuming training from checkpoint: {latest_checkpoint}")
            training_args.resume_from_checkpoint = latest_checkpoint
        else:
            logger.warning("No checkpoint found, starting training from scratch.")
    else:
        logger.warning("output_dir does not exist")

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO if training_args.local_rank in [-1, 0] else logging.WARN,
    )
    logger.warning(
        "Process rank: %s, device: %s, n_gpu: %s, distributed training: %s, 16-bits training: %s",
        training_args.local_rank,
        training_args.device,
        training_args.n_gpu,
        bool(training_args.local_rank != -1),
        training_args.fp16,
    )
    logger.info("Training/evaluation parameters %s", training_args)
    logger.info("MODEL parameters %s", model_args)

    set_seed(training_args.seed)


    tokenizer = AutoTokenizer.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir
    )
    # tokenizer.pad_token_id = tokenizer.unk_token_id
    # tokenizer.pad_token = tokenizer.unk_token
    # print("pad_token:" + str(tokenizer.pad_token))
    # print("unk_token:" + str(tokenizer.unk_token))
    # print("eos_token:" + str(tokenizer.eos_token))
    # tokenizer.add_special_tokens({'pad_token': '[PAD]', 'unk_token': '[UNK]'})
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # model_name_or_path is a trained repllama checkpoint, the encoder stays frozen and is the teacher,
    # only the downscaler is trained to keep the teacher's score distribution
    if not model_args.freeze_encoder:
        logger.warning("pretraining the downscaler needs a frozen encoder, setting freeze_encoder=True")
        model_args.freeze_encoder = True
    model = DualRepLLaMAScaleDistill.build(
        model_args,
        training_args,
        cache_dir=model_args.cache_dir,
    )

    train_dataset = HFTrainDataset(tokenizer=tokenizer, data_args=data_args,
                                   cache_dir=model_args.cache_dir)
    group_gloo = torch.distributed.new_group(backend="gloo",timeout=timedelta(minutes=60))
    if training_args.local_rank > 0:
        print("Waiting for main process to perform the mapping")
        torch.distributed.monitored_barrier(group=group_gloo,timeout=timedelta(hours=2))
    train_dataset = TrainDataset(data_args, train_dataset.process(), tokenizer)
    if training_args.local_rank == 0:
        print("Loading results from main process")
        torch.distributed.monitored_barrier(group=group_gloo,timeout=timedelta(hours=2))
    torch.distributed.destroy_process_group(group=group_gloo)
    
    trainer_cls = TevatronTrainer
    trainer = trainer_cls(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=TrainCollator(
            tokenizer,
            max_p_len=data_args.passage_max_len,
            max_q_len=data_args.query_max_len
        ),
    )
    train_dataset.trainer = trainer

    trainer.train()  # TODO: resume training
    trainer.save_model()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(training_args.output_dir)


if __name__ == "__main__":
    main()
