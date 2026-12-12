import os
import random
from dataclasses import dataclass
from typing import List, Tuple

import datasets
from datasets import load_dataset
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, BatchEncoding, DataCollatorWithPadding
import ujson
from tevatron.retriever.arguments import DataArguments

from trainer import TevatronTrainer

import logging
logger = logging.getLogger(__name__)

def read_msmarco_corpus(corpus_path):
    pid_to_doc = {}
    with open(corpus_path) as fin:
        for line in fin:
            pid, text = line.strip().split("\t")
            pid_to_doc[pid] = (None, text)
    return pid_to_doc 

class DualEncoderDatasetForNCE(Dataset):
    def __init__(self, corpus_path, train_path, n_negs=30):
        self.pid_to_doc = read_msmarco_corpus(corpus_path)
        print("size of corpus = {}".format(len(self.pid_to_doc)))
        
        self.examples = []
        with open(train_path) as fin:
            for line in fin:
                example = ujson.loads(line)
                
                query, pos_pid, neg_pids = example["question"], example["pos_pid"], example["neg_pids"]
                self.examples.append((query, pos_pid, neg_pids))
        self.n_negs = n_negs
        
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        query, pos_pid, neg_pids = self.examples[idx]
        
        #if self.data_source == "wiki" or self.data_source == "msmarco":
            # for wiki data, there exits some cases that the negative samples are not enough
            # in this case, we will sample with replacement
        sample_neg_pids = random.choices(neg_pids, k=self.n_negs) if len(neg_pids) < self.n_negs else \
                random.sample(neg_pids, k=self.n_negs)
        #else:
        #    sample_neg_pids = random.sample(neg_pids, k=self.n_negs)
        
        pos_text = self.pid_to_doc[pos_pid]
        neg_texts = [] 
        for neg_pid in sample_neg_pids:
            neg_texts.append(self.pid_to_doc[neg_pid])
        
        return {
            'query': query,
            'positive_passages': [{"title":"","text":pos_text}],
            'negative_passages': [{"title":"","text":neg_text} for neg_text in neg_texts]
        }

class HFTrainDataset:
    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, cache_dir: str):
        data_files = data_args.dataset_path
        if data_files:
            data_files = {data_args.dataset_split: data_files}
        #if data_args.use_custom_load:
        #    assert(data_args.load_method != None)
        #    if data_args.load_method.lower() == 'lion':
        #        self.dataset = DualEncoderDatasetForNCE(os.environ.get('MSMARCO_COLLECTION', 'msmarco/collection.tsv'),data_args.dataset_name)
        #else:    
        self.dataset = load_dataset(data_args.dataset_name, data_args.dataset_config, trust_remote_code=True,
                                    data_files=data_files, cache_dir=cache_dir)[data_args.dataset_split]
        self.preprocessor = LionPreProcessor if (data_args.load_method or '').lower() == 'lion' else TrainPreProcessor
        self.tokenizer = tokenizer
        self.query_max_len = data_args.query_max_len
        self.passage_max_len = data_args.passage_max_len
        self.neg_num = data_args.train_group_size - 1
        self.separator = getattr(self.tokenizer, ' ', ' ')

    def process(self, shard_num=1, shard_idx=0):
        self.dataset = self.dataset.shard(shard_num, shard_idx)
        if self.preprocessor is not None:
            self.dataset = self.dataset.map(
                self.preprocessor(self.tokenizer, self.query_max_len, self.passage_max_len, self.separator),
                batched=False,
                remove_columns=self.dataset.column_names,
                desc="Running tokenizer on train dataset",
            )
        return self.dataset

class LionPreProcessor:
    def __init__(self, tokenizer, query_max_length=32, text_max_length=256, separator=' ',n_negs=25):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.text_max_length = text_max_length
        self.separator = separator
        self.pid_to_doc = read_msmarco_corpus(os.environ.get('MSMARCO_COLLECTION', 'msmarco/collection.tsv'))
        self.examples = []
        self.n_negs = n_negs

    def __call__(self, example):
        query = self.tokenizer.encode('query: ' + example['question'],
                                      add_special_tokens=False,
                                      max_length=self.query_max_length-3,
                                      truncation=True)
        positives = []
        pos = {'text': self.pid_to_doc[example['pos_pid']][1]}
        #for pos in example['positive_passages']:
        text = pos['title'] + self.separator + pos['text'] if 'title' in pos else pos['text']
        positives.append(self.tokenizer.encode('passage: ' + text,
                                                add_special_tokens=False,
                                                max_length=self.text_max_length-3,
                                                truncation=True))
        
        neg_pids = example["neg_pids"]
        sample_neg_pids = random.choices(neg_pids, k=self.n_negs) if len(neg_pids) < self.n_negs else \
                random.sample(neg_pids, k=self.n_negs)
        negatives = []
        for neg_pid in sample_neg_pids:
            neg =  {'text': self.pid_to_doc[neg_pid][1]}
            text = neg['title'] + self.separator + neg['text'] if 'title' in neg else neg['text']
            negatives.append(self.tokenizer.encode('passage: ' + text,
                                                   add_special_tokens=False,
                                                   max_length=self.text_max_length-3,
                                                   truncation=True))
        return {'query': query, 'positives': positives, 'negatives': negatives}

class TrainPreProcessor:
    def __init__(self, tokenizer, query_max_length=32, text_max_length=256, separator=' '):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length
        self.text_max_length = text_max_length
        self.separator = separator

    def __call__(self, example):
        query = self.tokenizer.encode('query: ' + example['query'],
                                      add_special_tokens=False,
                                      max_length=self.query_max_length-3,
                                      truncation=True)
        positives = []
        for pos in example['positive_passages']:
            text = pos['title'] + self.separator + pos['text'] if 'title' in pos else pos['text']
            positives.append(self.tokenizer.encode('passage: ' + text,
                                                   add_special_tokens=False,
                                                   max_length=self.text_max_length-3,
                                                   truncation=True))
        negatives = []
        for neg in example['negative_passages']:
            text = neg['title'] + self.separator + neg['text'] if 'title' in neg else neg['text']
            negatives.append(self.tokenizer.encode('passage: ' + text,
                                                   add_special_tokens=False,
                                                   max_length=self.text_max_length-3,
                                                   truncation=True))
        return {'query': query, 'positives': positives, 'negatives': negatives}


class HFQueryDataset:
    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, cache_dir: str):
        data_files = data_args.dataset_path
        if data_files:
            data_files = {data_args.dataset_split: data_files}
        #print(data_args.dataset_name)
        self.dataset = load_dataset(data_args.dataset_name, data_args.dataset_config, trust_remote_code=True,
                                    data_files=data_files, cache_dir=cache_dir)[data_args.dataset_split]
        #print(self.dataset)
        #print(self.dataset[0])
        self.preprocessor = QueryPreProcessor
        self.tokenizer = tokenizer
        self.query_max_len = data_args.query_max_len

    def process(self, shard_num=1, shard_idx=0):
        self.dataset = self.dataset.shard(shard_num, shard_idx)
        if self.preprocessor is not None:
            self.dataset = self.dataset.map(
                self.preprocessor(self.tokenizer, self.query_max_len),
                batched=False,
                remove_columns=self.dataset.column_names,
                desc="Running tokenization",
            )
        return self.dataset



class QueryPreProcessor:
    def __init__(self, tokenizer, query_max_length=32):
        self.tokenizer = tokenizer
        self.query_max_length = query_max_length

    def __call__(self, example):
        query_id = example['query_id']
        query = self.tokenizer.encode('query: ' + example['query'],
                                      add_special_tokens=False,
                                      max_length=self.query_max_length-3,
                                      truncation=True)
        return {'text_id': query_id, 'text': query, 'raw_text': example['query']}


class HFCorpusDataset:
    def __init__(self, tokenizer: PreTrainedTokenizer, data_args: DataArguments, cache_dir: str):
        data_files = data_args.dataset_path
        if data_files:
            data_files = {data_args.dataset_split: data_files}
        self.dataset = load_dataset(data_args.dataset_name, data_args.dataset_config, trust_remote_code=True,
                                    data_files=data_files, cache_dir=cache_dir)[data_args.dataset_split]
        script_prefix = data_args.dataset_name
        if script_prefix.endswith('-corpus'):
            script_prefix = script_prefix[:-7]
        self.preprocessor = CorpusPreProcessor
        self.tokenizer = tokenizer
        self.passage_max_len = data_args.passage_max_len
        self.separator = getattr(self.tokenizer, ' ', ' ')

    def process(self, shard_num=1, shard_idx=0):
        self.dataset = self.dataset.shard(shard_num, shard_idx)
        if self.preprocessor is not None:
            self.dataset = self.dataset.map(
                self.preprocessor(self.tokenizer, self.passage_max_len, self.separator),
                batched=False,
                remove_columns=self.dataset.column_names,
                desc="Running tokenization",
            )
        return self.dataset


class CorpusPreProcessor:
    def __init__(self, tokenizer, text_max_length=256, separator=' '):
        self.tokenizer = tokenizer
        self.text_max_length = text_max_length
        self.separator = separator

    def __call__(self, example):
        docid = example['docid']
        raw_text = example['title'] + self.separator + example['text'] if 'title' in example else example['text']
        text = self.tokenizer.encode('passage: ' + raw_text,
                                     add_special_tokens=False,
                                     max_length=self.text_max_length-3,
                                     truncation=True)
        return {'text_id': docid, 'text': text, 'raw_text': raw_text}

class TrainDataset(Dataset):
    def __init__(
            self,
            data_args: DataArguments,
            dataset: datasets.Dataset,
            tokenizer: PreTrainedTokenizer,
            trainer: TevatronTrainer = None,
    ):
        self.train_data = dataset
        self.tok = tokenizer
        self.trainer = trainer

        self.data_args = data_args
        self.total_len = len(self.train_data)

    def create_one_example(self, text_encoding: List[int], is_query=False):
        item = self.tok.prepare_for_model(
            text_encoding + [self.tok.eos_token_id],
            truncation='only_first',
            max_length=self.data_args.query_max_len if is_query else self.data_args.passage_max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return item

    def __len__(self):
        return self.total_len

    def __getitem__(self, item) -> Tuple[BatchEncoding, List[BatchEncoding]]:
        group = self.train_data[item]
        epoch = int(self.trainer.state.epoch)

        _hashed_seed = hash(item + self.trainer.args.seed)

        qry = group['query']
        encoded_query = self.create_one_example(qry, is_query=True)

        encoded_passages = []
        group_positives = group['positives']
        group_negatives = group['negatives']

        if self.data_args.positive_passage_no_shuffle:
            pos_psg = group_positives[0]
        else:
            pos_psg = group_positives[(_hashed_seed + epoch) % len(group_positives)]
        encoded_passages.append(self.create_one_example(pos_psg))

        negative_size = self.data_args.train_group_size - 1
        if len(group_negatives) < negative_size:
            negs = random.choices(group_negatives, k=negative_size)
        elif self.data_args.train_group_size == 1:
            negs = []
        elif self.data_args.negative_passage_no_shuffle:
            negs = group_negatives[:negative_size]
        else:
            _offset = epoch * negative_size % len(group_negatives)
            negs = [x for x in group_negatives]
            random.Random(_hashed_seed).shuffle(negs)
            negs = negs * 2
            negs = negs[_offset: _offset + negative_size]

        for neg_psg in negs:
            encoded_passages.append(self.create_one_example(neg_psg))

        return encoded_query, encoded_passages


class EncodeDataset(Dataset):
    input_keys = ['text_id', 'text']

    def __init__(self, dataset: datasets.Dataset, tokenizer: PreTrainedTokenizer, max_len=128):
        self.encode_data = dataset
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.encode_data)

    def __getitem__(self, item) -> Tuple[str, BatchEncoding]:
        text_id, text = (self.encode_data[item][f] for f in self.input_keys)
        encoded_text = self.tok.prepare_for_model(
            text + [self.tok.eos_token_id],
            max_length=self.max_len,
            truncation='only_first',
            padding=False,
            return_token_type_ids=False,
        )
        return text_id, encoded_text


@dataclass
class TrainCollator(DataCollatorWithPadding):
    """
    Wrapper that does conversion from List[Tuple[encode_qry, encode_psg]] to List[qry], List[psg]
    and pass batch separately to the actual collator.
    Abstract out data detail for the model.
    """
    max_q_len: int = 32
    max_p_len: int = 128

    def __call__(self, features):
        qq = [f[0] for f in features]
        dd = [f[1] for f in features]

        if isinstance(qq[0], list):
            qq = sum(qq, [])
        if isinstance(dd[0], list):
            dd = sum(dd, [])

        q_collated = self.tokenizer.pad(
            qq,
            padding='max_length',
            max_length=self.max_q_len,
            return_tensors="pt",
        )
        d_collated = self.tokenizer.pad(
            dd,
            padding='max_length',
            max_length=self.max_p_len,
            return_tensors="pt",
        )

        return q_collated, d_collated


@dataclass
class EncodeCollator(DataCollatorWithPadding):
    def __call__(self, features):
        text_ids = [x[0] for x in features]
        text_features = [x[1] for x in features]
        collated_features = super().__call__(text_features)
        return text_ids, collated_features