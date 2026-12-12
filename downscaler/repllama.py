import torch
import torch.nn as nn
from torch import Tensor
from transformers import LlamaModel, PreTrainedModel
import logging
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from tevatron.retriever.modeling.encoder import EncoderModel, EncoderOutput
from wrapper import TwoLlama, LlamaScaler
logger = logging.getLogger(__name__)


class RepLLaMA(EncoderModel):
    def __init__(self,
                 lm_q: PreTrainedModel,
                 lm_p: PreTrainedModel,
                 pooler: nn.Module = None,
                 untie_encoder: bool = False,
                 negatives_x_device: bool = False
                 ):
        super().__init__(lm_q)
        self.config = lm_q.config

    def encode_passage(self, psg):
        if psg is None:
            return None
        psg_out = self.encoder(**psg, output_hidden_states=True)
        p_hidden = psg_out.hidden_states[-1]
        attention_mask = psg['attention_mask']
        # p_reps is the last token representation that is not padding
        sequence_lengths = attention_mask.sum(dim=1)
        last_token_indices = sequence_lengths - 1
        p_reps = p_hidden[torch.arange(p_hidden.size(0)), last_token_indices]
        p_reps = nn.functional.normalize(p_reps, p=2, dim=-1)
        return p_reps

    def encode_query(self, qry):
        if qry is None:
            return None
        qry_out = self.encoder(**qry, output_hidden_states=True)
        q_hidden = qry_out.hidden_states[-1]
        attention_mask = qry['attention_mask']
        # q_reps is the last token representation that is not padding
        sequence_lengths = attention_mask.sum(dim=1)
        last_token_indices = sequence_lengths - 1
        q_reps = q_hidden[torch.arange(q_hidden.size(0)), last_token_indices]
        q_reps = nn.functional.normalize(q_reps, p=2, dim=-1)
        return q_reps


    def compute_similarity(self, q_reps, p_reps):
        return torch.matmul(q_reps, p_reps.transpose(0, 1)) / 0.01
    
    def gradient_checkpointing_enable(self):
        self.encoder.base_model.gradient_checkpointing_enable()

    
    @staticmethod
    def build_peft_model(peft_model_name):
        config = LoraConfig.from_pretrained(peft_model_name)
        config.inference_mode = False
        base_model = LlamaModel.from_pretrained(config.base_model_name_or_path)
        model = get_peft_model(base_model, config)
        model.print_trainable_parameters()
        return model
    

    @classmethod
    def build(
            cls,
            model_args,
            train_args,
            **hf_kwargs,
    ):
        base_model = LlamaModel.from_pretrained(model_args.model_name_or_path, **hf_kwargs)
        if train_args.gradient_checkpointing:
            base_model.enable_input_require_grads()
        
        if base_model.config.pad_token_id is None:
            base_model.config.pad_token_id = 0

        peft_config = LoraConfig(
            base_model_name_or_path=model_args.model_name_or_path,
            task_type=TaskType.FEATURE_EXTRACTION,
            r=32,
            lora_alpha=64,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "o_proj", "down_proj", "up_proj", "gate_proj"],
            inference_mode=False
        )
        
        hf_model = get_peft_model(base_model, peft_config)
        model = cls(
            lm_q=hf_model,
            lm_p=hf_model,
            pooler=None,
            untie_encoder=False
        )
        return model
    
    @classmethod
    def load(
            cls,
            model_name_or_path,
            **hf_kwargs,
    ):
        #config = LoraConfig.from_pretrained(model_name_or_path)
        #base_model = LlamaModel.from_pretrained(config.base_model_name_or_path)
        base_model = LlamaModel.from_pretrained(model_name_or_path)
        if base_model.config.pad_token_id is None:
            base_model.config.pad_token_id = 0
        #hf_model = PeftModel.from_pretrained(base_model, model_name_or_path, config=config, is_trainable=False)
        #hf_model = hf_model.merge_and_unload()
        model = cls(
            lm_q=base_model,
            lm_p=base_model,
            pooler=None,
            untie_encoder=False
        )
        return model

    def save(self, output_dir: str, **kwargs):
        self.encoder.save_pretrained(output_dir,state_dict=kwargs.get("state_dict", None))

class DualRepLLaMA(EncoderModel):
    def __init__(self,
                 lm_q: torch.nn.Module,
                 #lm_p: PreTrainedModel, #I dont think it is even in Parent Class
                 pooler: nn.Module = None,
                 untie_encoder: bool = False,
                 negatives_x_device: bool = False
                 ):
        super().__init__(lm_q)
        self.config = lm_q.config_for_trainer

    def encode_passage(self, psg, return_hidden=False):
        '''
        return_hidden: also return the l2-normalized last-layer representation of every position,
        [bz, seq_len, dim] including padding positions; mask them with psg['attention_mask']
        '''
        if psg is None:
            return None
        psg_out = self.encoder.encode_doc(psg, output_hidden_states=True)
        p_hidden = psg_out.hidden_states[-1]
        attention_mask = psg['attention_mask']
        # p_reps is the last token representation that is not padding
        sequence_lengths = attention_mask.sum(dim=1)
        last_token_indices = sequence_lengths - 1
        p_reps = p_hidden[torch.arange(p_hidden.size(0)), last_token_indices]
        p_reps = nn.functional.normalize(p_reps, p=2, dim=-1)
        if return_hidden:
            return p_reps, nn.functional.normalize(p_hidden, p=2, dim=-1)
        return p_reps

    def encode_query(self, qry, return_hidden=False):
        '''
        return_hidden: also return the l2-normalized last-layer representation of every position,
        [bz, seq_len, dim] including padding positions; mask them with qry['attention_mask']
        '''
        if qry is None:
            return None
        qry_out = self.encoder.encode_query(qry, output_hidden_states=True)
        q_hidden = qry_out.hidden_states[-1]
        attention_mask = qry['attention_mask']
        # q_reps is the last token representation that is not padding
        sequence_lengths = attention_mask.sum(dim=1)
        last_token_indices = sequence_lengths - 1
        q_reps = q_hidden[torch.arange(q_hidden.size(0)), last_token_indices]
        q_reps = nn.functional.normalize(q_reps, p=2, dim=-1)
        if return_hidden:
            return q_reps, nn.functional.normalize(q_hidden, p=2, dim=-1)
        return q_reps


    def compute_similarity(self, q_reps, p_reps):
        return torch.matmul(q_reps, p_reps.transpose(0, 1)) / 0.01
    
    def gradient_checkpointing_enable(self):
        self.encoder.gradient_checkpointing_enable()

    def set_pad_token_id(self,tok_id):
        self.encoder.set_pad_token_id(tok_id)
    
    @staticmethod
    def build_peft_model(peft_model_name):
        config = LoraConfig.from_pretrained(peft_model_name)
        config.inference_mode = False
        base_model = TwoLlama.from_pretrained(config.base_model_name_or_path)
        base_model.peft_model(config)
        for name,params in base_model.named_parameters():
            if params.requires_grad is True:
                print(name)
        return base_model
    

    @classmethod
    def build(
            cls,
            model_args,
            train_args,
            **hf_kwargs,
    ):
        base_model = TwoLlama.from_pretrained(model_args.model_name_or_path,model_name_query=model_args.model_query_name_or_path, \
                                              sep=model_args.sep,doc_layers=model_args.doc_layers,query_layers=model_args.query_layers, \
                                              **hf_kwargs)
        if train_args.gradient_checkpointing:
            base_model.enable_input_require_grads()
        
        base_model.set_pad_token_id(0)

        peft_config = LoraConfig(
            base_model_name_or_path=model_args.model_name_or_path,
            task_type=TaskType.FEATURE_EXTRACTION,
            r=32,
            lora_alpha=64,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "o_proj", "down_proj", "up_proj", "gate_proj"],
            inference_mode=False
        )
        if model_args.sep and (not model_args.no_doc_lora or not model_args.no_query_lora):
            base_model.peft_model(peft_config,peft_doc=not model_args.no_doc_lora,peft_query=not model_args.no_query_lora)
        if not model_args.sep and not model_args.no_doc_lora:
            base_model.peft_model(peft_config)
        #hf_model = get_peft_model(base_model, peft_config)
        model = cls(
            lm_q=base_model,
            #lm_p=base_model,
            pooler=None,
            untie_encoder=False
        )
        return model
    
    @classmethod
    def load(
            cls,
            model_name_or_path,
            **hf_kwargs,
    ):
        #config = LoraConfig.from_pretrained(model_name_or_path)
        #base_model = LlamaModel.from_pretrained(config.base_model_name_or_path)
        base_model = TwoLlama.from_pretrained(model_name_or_path)
        #if base_model.config.pad_token_id is None:
        base_model.set_pad_token_id(0)
        #hf_model = PeftModel.from_pretrained(base_model, model_name_or_path, config=config, is_trainable=False)
        #hf_model = hf_model.merge_and_unload()
        model = cls(
            lm_q=base_model,
            #lm_p=base_model,
            pooler=None,
            untie_encoder=False
        )
        return model

    def save(self, output_dir: str, **kwargs):
        self.encoder.save_pretrained(output_dir,state_dict=kwargs.get("state_dict", None))



class DualRepLLaMAScale(DualRepLLaMA):
    def __init__(self,
                 lm_q: torch.nn.Module,
                 #lm_p: PreTrainedModel, #I dont think it is even in Parent Class
                 pooler: nn.Module = None,
                 untie_encoder: bool = False,
                 negatives_x_device: bool = False
                 ):
        super().__init__(lm_q)
        self.config = lm_q.config_for_trainer

    def encode_passage(self, psg, return_hidden=False):
        '''
        return_hidden: also return the l2-normalized last-layer representation of every position,
        [bz, seq_len, dim] including padding positions; mask them with psg['attention_mask']
        '''
        if psg is None:
            return None
        psg_out = self.encoder.encode_doc(psg, output_hidden_states=True)
        p_hidden = psg_out.hidden_states[-1]
        attention_mask = psg['attention_mask']
        # p_reps is the last token representation that is not padding
        sequence_lengths = attention_mask.sum(dim=1)
        last_token_indices = sequence_lengths - 1
        p_reps = p_hidden[torch.arange(p_hidden.size(0)), last_token_indices]
        p_reps = nn.functional.normalize(p_reps, p=2, dim=-1)
        if return_hidden:
            return p_reps, nn.functional.normalize(p_hidden, p=2, dim=-1)
        return p_reps

    def encode_query(self, qry, return_hidden=False):
        '''
        return_hidden: also return the l2-normalized last-layer representation of every position,
        [bz, seq_len, dim] including padding positions; mask them with qry['attention_mask']
        '''
        if qry is None:
            return None
        qry_out = self.encoder.encode_query(qry, output_hidden_states=True)
        q_hidden = qry_out.hidden_states[-1]
        attention_mask = qry['attention_mask']
        # q_reps is the last token representation that is not padding
        sequence_lengths = attention_mask.sum(dim=1)
        last_token_indices = sequence_lengths - 1
        q_reps = q_hidden[torch.arange(q_hidden.size(0)), last_token_indices]
        q_reps = nn.functional.normalize(q_reps, p=2, dim=-1)
        if return_hidden:
            return q_reps, nn.functional.normalize(q_hidden, p=2, dim=-1)
        return q_reps


    def compute_similarity(self, q_reps, p_reps):
        return torch.matmul(q_reps, p_reps.transpose(0, 1)) / 0.01
    
    def gradient_checkpointing_enable(self, **kwargs):
        '''
        the HF Trainer calls this with gradient_checkpointing_kwargs=...
        '''
        self.encoder.gradient_checkpointing_enable(**kwargs)


    @staticmethod
    def build_peft_model(peft_model_name):
        config = LoraConfig.from_pretrained(peft_model_name)
        config.inference_mode = False
        base_model = LlamaScaler.from_pretrained(config.base_model_name_or_path)
        base_model.peft_model(config)
        for name,params in base_model.named_parameters():
            if params.requires_grad is True:
                print(name)
        return base_model
    

    @classmethod
    def build(
            cls,
            model_args,
            train_args,
            **hf_kwargs,
    ):
        base_model = LlamaScaler.from_pretrained(model_args.model_name_or_path,model_name_query=model_args.model_query_name_or_path, \
                                              sep=model_args.sep,doc_layers=model_args.doc_layers,query_layers=model_args.query_layers, \
                                              freeze_encoder=model_args.freeze_encoder, out_dim = model_args.out_dim, \
                                              downscaler_path=model_args.downscaler_path, **hf_kwargs)
        # a frozen encoder has nothing to train, so don't make its inputs require grad (it would backprop through the whole llama)
        if train_args.gradient_checkpointing and not base_model.config.freeze_encoder:
            base_model.enable_input_require_grads()
        
        base_model.set_pad_token_id(0)

        peft_config = LoraConfig(
            base_model_name_or_path=model_args.model_name_or_path,
            task_type=TaskType.FEATURE_EXTRACTION,
            r=32,
            lora_alpha=64,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "o_proj", "down_proj", "up_proj", "gate_proj"],
            inference_mode=False
        )
        if model_args.sep and (not model_args.no_doc_lora or not model_args.no_query_lora):
            base_model.peft_model(peft_config,peft_doc=not model_args.no_doc_lora,peft_query=not model_args.no_query_lora)
        if not model_args.sep and not model_args.no_doc_lora:
            base_model.peft_model(peft_config)
        #hf_model = get_peft_model(base_model, peft_config)
        model = cls(
            lm_q=base_model,
            #lm_p=base_model,
            pooler=None,
            untie_encoder=False
        )
        return model
    
    @classmethod
    def load(
            cls,
            model_name_or_path,
            **hf_kwargs,
    ):
        #config = LoraConfig.from_pretrained(model_name_or_path)
        #base_model = LlamaModel.from_pretrained(config.base_model_name_or_path)
        base_model = LlamaScaler.from_pretrained(model_name_or_path)
        #if base_model.config.pad_token_id is None:
        base_model.set_pad_token_id(0)
        #hf_model = PeftModel.from_pretrained(base_model, model_name_or_path, config=config, is_trainable=False)
        #hf_model = hf_model.merge_and_unload()
        model = cls(
            lm_q=base_model,
            #lm_p=base_model,
            pooler=None,
            untie_encoder=False
        )
        return model

    def save(self, output_dir: str, **kwargs):
        self.encoder.save_pretrained(output_dir,state_dict=kwargs.get("state_dict", None))

class DualRepLLaMAScaleDistill(DualRepLLaMAScale):
    '''
    pretrain the downscaler from a trained repllama: the frozen encoder is both teacher and student,
    teacher scores use the original last token embedding, student scores use the downscaled one,
    loss = KL(teacher || student) over the in-batch passages of each query
    '''
    def _teacher_student_reps(self, inputs, encode_raw, downscale):
        # the encoder is frozen, only the downscaler needs a graph
        with torch.no_grad():
            hidden = encode_raw(inputs).last_hidden_state
            # the last token representation that is not padding
            last_token_indices = inputs['attention_mask'].sum(dim=1) - 1
            reps = hidden[torch.arange(hidden.size(0)), last_token_indices]
        teacher_reps = nn.functional.normalize(reps, p=2, dim=-1)
        student_reps = nn.functional.normalize(downscale(reps), p=2, dim=-1)
        return teacher_reps, student_reps

    def forward(self, query=None, passage=None):
        # inference only needs the student, same as DualRepLLaMAScale
        if query is None or passage is None:
            return super().forward(query=query, passage=passage)

        t_q_reps, q_reps = self._teacher_student_reps(query, self.encoder.encode_query_raw, self.encoder.query_downscale)
        t_p_reps, p_reps = self._teacher_student_reps(passage, self.encoder.encode_doc_raw, self.encoder.doc_downscale)
        if self.is_ddp:
            t_q_reps = self._dist_gather_tensor(t_q_reps)
            t_p_reps = self._dist_gather_tensor(t_p_reps)
            q_reps = self._dist_gather_tensor(q_reps)
            p_reps = self._dist_gather_tensor(p_reps)

        # [n_query, n_passage], softmax over all the in-batch passages of a query
        teacher_scores = self.compute_similarity(t_q_reps, t_p_reps).float()
        scores = self.compute_similarity(q_reps, p_reps).float()
        loss = nn.functional.kl_div(nn.functional.log_softmax(scores, dim=-1),
                                    nn.functional.log_softmax(teacher_scores, dim=-1),
                                    log_target=True, reduction='batchmean')
        if self.is_ddp:
            loss = loss * self.world_size  # counter average weight reduction
        return EncoderOutput(
            loss=loss,
            scores=scores,
            q_reps=q_reps,
            p_reps=p_reps,
        )
