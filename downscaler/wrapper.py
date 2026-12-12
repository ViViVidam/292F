import torch
from transformers import LlamaModel, PretrainedConfig
import os
import json
from peft import LoraConfig, PeftConfig, get_peft_model, PeftModel, TaskType
from downscaler import DownScaler

class TwoLlamaConfig(PretrainedConfig):
    def __init__(
        self,
        sep:bool=False,
        doc_layers:int=None,
        query_layers:int=None,
        **kwargs,
    ):
        self.sep = sep
        self.query_layers = query_layers
        self.doc_layers = doc_layers
        super().__init__(**kwargs)

class LlamaScalerConfig(PretrainedConfig):
    def __init__(
        self,
        sep:bool=False,
        doc_layers:int=None,
        query_layers:int=None,
        freeze_encoder:bool=None,
        out_dim:int=None,
        normalize_input:bool=False,
        **kwargs,
    ):
        self.sep = sep
        self.query_layers = query_layers
        self.doc_layers = doc_layers
        self.freeze_encoder = freeze_encoder
        self.out_dim = out_dim
        # l2-normalize the last hidden state before the downscaler, set by a downscaler from train_downscale_emb.py
        self.normalize_input = normalize_input
        super().__init__(**kwargs)

class TwoLlama(torch.nn.Module):
    '''
    the wrapper model to put 2 transformer model into one big model
    '''
    def __init__(self,sep:bool,model_name_doc:str,model_name_query:str=None,doc_layers:int=None,query_layers:int=None,config:TwoLlamaConfig=None):
        '''
        for single model, only takes model_name_doc and the doc_layer if not None
        '''
        super(TwoLlama,self).__init__()
        #self.sep = sep
        if config is None:
            self.config = TwoLlamaConfig(sep=sep,doc_layers=doc_layers,query_layers=query_layers)
        else:
            self.config = config
        print(f"model configuration sep:{self.config.sep}, doc layers {self.config.doc_layers}, query layers {self.config.query_layers}",flush=True)
        if sep:
            self.doc_encoder = LlamaModel.from_pretrained(model_name_doc,num_hidden_layers=self.config.doc_layers) if self.config.doc_layers \
                                    else LlamaModel.from_pretrained(model_name_doc)
            self.q_encoder = LlamaModel.from_pretrained(model_name_query,num_hidden_layers=self.config.query_layers) if self.config.query_layers \
                                    else LlamaModel.from_pretrained(model_name_query)
            self.config_for_trainer = self.doc_encoder.config
        else:
            self.model = LlamaModel.from_pretrained(model_name_doc,num_hidden_layers=self.config.doc_layers) if self.config.doc_layers \
                                    else LlamaModel.from_pretrained(model_name_doc)
            self.config_for_trainer = self.model.config
    def encode_doc(self,psg,output_hidden_states=False):
        if self.config.sep:
            return self.doc_encoder(**psg,output_hidden_states=output_hidden_states)
        return self.model(**psg,output_hidden_states=output_hidden_states)
    
    def encode_query(self,qry,output_hidden_states=False):
        if self.config.sep:
            return self.q_encoder(**qry,output_hidden_states=output_hidden_states)
        return self.model(**qry,output_hidden_states=output_hidden_states)
    
    def save_pretrained(self, output_dir: str, **kwargs):
        '''
        this methods always need to be implemented
        called in trainer.py
        better call sub model's save_pretrained function, otherwise the lora saving will need manual changes
        '''
        self.config.save_pretrained(output_dir)
        if self.config.sep:
            '''
            save doc and query model in seperate sub folder
            '''
            state_dict =kwargs.get("state_dict", None)
            assert(state_dict!=None)

            prefix = 'doc_encoder.'
            state_dict_doc = {}
            for k,v in state_dict.items():
                if k.startswith(prefix):
                    state_dict_doc[k] = v
            #{k:v if k.startswith(prefix) else continue for k,v in state_dict_doc.items()}
            state_dict_doc = {k[len(prefix):]: v for k, v in state_dict_doc.items()}  # trim prefix string from the key string
            self.doc_encoder.save_pretrained(os.path.join(output_dir,"doc_model"),state_dict=state_dict_doc)
            
            prefix = 'q_encoder.'
            state_dict_query = {}
            for k,v in state_dict.items():
                if k.startswith(prefix):
                    state_dict_query[k] = v
            #print(state_dict_query.keys())
            state_dict_query = {k[len(prefix):]: v for k, v in state_dict_query.items()}  # trim prefix string from the key string
            #print(state_dict_query.keys())
            self.q_encoder.save_pretrained(os.path.join(output_dir,"query_model"),state_dict=state_dict_query)
        else:
            prefix = 'model.'
            state_dict=kwargs.get("state_dict", None)
            assert all(k.startswith(prefix) for k in state_dict.keys()), list(state_dict.keys())
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}    
            self.model.save_pretrained(os.path.join(output_dir,"model"),state_dict=state_dict)
    
    @classmethod
    def from_pretrained(cls, output_dir: str, **kwargs):
        '''
        this is called in repllama.py
        '''
        if os.path.isdir(os.path.join(output_dir,"doc_model")) and os.path.isdir(os.path.join(output_dir,"query_model")):
            model_config = TwoLlamaConfig.from_pretrained(output_dir)
            model = cls(sep=True,model_name_doc=os.path.join(output_dir,"doc_model"), \
                        model_name_query=os.path.join(output_dir,"query_model"),config=model_config)
            return model
        elif os.path.isdir(os.path.join(output_dir,"model")):
            model_config = TwoLlamaConfig.from_pretrained(output_dir)
            model = cls(sep=False,model_name_doc = os.path.join(output_dir,"model"),config=model_config)
        else:
            '''
            fetch from remote
            '''
            sep = kwargs.get('sep',False)
            doc_layers = kwargs.get('doc_layers',None)
            query_layers = kwargs.get('query_layers',None)
            model_name_query = kwargs.get('model_name_query',None)
            model_config=None
            #model_config = TwoLlamaConfig(sep=sep,doc_layers=doc_layers,query_layers=query_layers)
            if sep:    
                model = cls(sep,model_name_doc=output_dir,model_name_query=model_name_query,\
                            doc_layers=doc_layers, query_layers=query_layers, config=model_config)
            else:
                model = cls(sep,model_name_doc=output_dir,doc_layers = doc_layers, config=model_config)
        return model
    
    def enable_input_require_grads(self):
        if self.config.sep:
            self.q_encoder.enable_input_require_grads()
            self.doc_encoder.enable_input_require_grads()
        else:
            self.model.enable_input_require_grads()
    
    def set_pad_token_id(self,token_id):
        '''
        set pad token to the model below only if the pad_token_id is None
        '''
        if self.config.sep:
            if self.q_encoder.config.pad_token_id is None:
                self.q_encoder.config.pad_token_id = token_id
            if self.doc_encoder.config.pad_token_id is None:
                self.doc_encoder.config.pad_token_id = token_id
        else:
            if self.model.config.pad_token_id is None:
                self.model.config.pad_token_id = token_id

    def peft_model(self,peft_config:LoraConfig,peft_doc=True, peft_query = True):
        if self.config.sep:
            if peft_doc:
                self.doc_encoder = get_peft_model(self.doc_encoder, peft_config)
                print("doc encoder will use lora training",flush=True)
            if peft_query:
                self.q_encoder = get_peft_model(self.q_encoder,peft_config)
                print("query encoder will use lora training",flush=True)
        else:
            if peft_doc:
                self.model = get_peft_model(self.model,peft_config)
                print("encoder will use lora training",flush=True)



def load_llama(model_name:str,num_hidden_layers:int=None,trainable_adapter:bool=False):
    '''
    model_name is a full llama or a lora adapter dir (e.g. the model/ of a trained repllama).
    an adapter is loaded with PeftModel so it can keep training (trainable_adapter),
    LlamaModel.from_pretrained would attach it through the transformers integration for inference only
    '''
    kwargs = {'num_hidden_layers':num_hidden_layers} if num_hidden_layers else {}
    if os.path.isfile(os.path.join(model_name,"adapter_config.json")):
        peft_config = PeftConfig.from_pretrained(model_name)
        base_model = LlamaModel.from_pretrained(peft_config.base_model_name_or_path,**kwargs)
        print(f"loaded lora adapter {model_name} on {peft_config.base_model_name_or_path}, trainable {trainable_adapter}",flush=True)
        return PeftModel.from_pretrained(base_model,model_name,is_trainable=trainable_adapter)
    return LlamaModel.from_pretrained(model_name,**kwargs)


class LlamaScaler(torch.nn.Module):
    '''
    TwoLlama with a DownScaler (hidden_size -> out_dim MLP) on top of the last layer of each encoder
    sep: doc_downscaler / q_downscaler, one per encoder; not sep: one shared downscaler
    '''
    downscaler_file = "downscaler.pt"
    downscaler_prefixes = ('doc_downscaler.','q_downscaler.','downscaler.')

    def __init__(self,sep:bool,model_name_doc:str,model_name_query:str=None,doc_layers:int=None,query_layers:int=None,freeze_encoder:bool=None,out_dim=None,config:LlamaScalerConfig=None):
        '''
        for single model, only takes model_name_doc and the doc_layer if not None
        '''
        super(LlamaScaler,self).__init__()
        if config is None:
            self.config = LlamaScalerConfig(sep=sep,doc_layers=doc_layers,query_layers=query_layers,freeze_encoder=freeze_encoder,out_dim=out_dim)
        else:
            self.config = config
        print(f"model configuration sep:{self.config.sep}, doc layers {self.config.doc_layers}, query layers {self.config.query_layers}, " \
              f"freeze encoder {self.config.freeze_encoder}, out dim {self.config.out_dim}, normalize input {self.config.normalize_input}",flush=True)
        trainable_adapter = not self.config.freeze_encoder
        if self.config.sep:
            self.doc_encoder = load_llama(model_name_doc,self.config.doc_layers,trainable_adapter)
            self.q_encoder = load_llama(model_name_query,self.config.query_layers,trainable_adapter)
            if self.config.freeze_encoder:
                for param in self.doc_encoder.parameters():
                    param.requires_grad = False
                for param in self.q_encoder.parameters():
                    param.requires_grad = False
            self.doc_downscaler = DownScaler(config=self.doc_encoder.config,out_dim=self.config.out_dim)
            self.q_downscaler = DownScaler(config=self.q_encoder.config,out_dim=self.config.out_dim)
            self.config_for_trainer = self.doc_encoder.config
        else:
            self.model = load_llama(model_name_doc,self.config.doc_layers,trainable_adapter)
            if self.config.freeze_encoder:
                for param in self.model.parameters():
                    param.requires_grad = False
            self.downscaler = DownScaler(config=self.model.config,out_dim=self.config.out_dim)
            self.config_for_trainer = self.model.config

    @staticmethod
    def _downscale(out,downscaler):
        '''
        apply the downscaler to every position of the last layer, so the output has the same fields as LlamaModel's:
        out.last_hidden_state and out.hidden_states[-1] become [bz, seq_len, out_dim]
        '''
        last_hidden = downscaler(out.last_hidden_state)
        out.last_hidden_state = last_hidden
        if out.hidden_states is not None:
            out.hidden_states = out.hidden_states[:-1] + (last_hidden,)
        return out

    def encode_doc_raw(self,psg,output_hidden_states=False):
        '''
        encoder output without the downscaler, same as TwoLlama.encode_doc
        '''
        if self.config.sep:
            return self.doc_encoder(**psg,output_hidden_states=output_hidden_states)
        return self.model(**psg,output_hidden_states=output_hidden_states)

    def encode_query_raw(self,qry,output_hidden_states=False):
        '''
        encoder output without the downscaler, same as TwoLlama.encode_query
        '''
        if self.config.sep:
            return self.q_encoder(**qry,output_hidden_states=output_hidden_states)
        return self.model(**qry,output_hidden_states=output_hidden_states)

    def _downscaler_input(self,hidden):
        return torch.nn.functional.normalize(hidden,p=2,dim=-1) if self.config.normalize_input else hidden

    def doc_downscale(self,hidden):
        hidden = self._downscaler_input(hidden)
        return self.doc_downscaler(hidden) if self.config.sep else self.downscaler(hidden)

    def query_downscale(self,hidden):
        hidden = self._downscaler_input(hidden)
        return self.q_downscaler(hidden) if self.config.sep else self.downscaler(hidden)

    def encode_doc(self,psg,output_hidden_states=False):
        return self._downscale(self.encode_doc_raw(psg,output_hidden_states=output_hidden_states),self.doc_downscale)

    def encode_query(self,qry,output_hidden_states=False):
        return self._downscale(self.encode_query_raw(qry,output_hidden_states=output_hidden_states),self.query_downscale)

    def save_pretrained(self, output_dir: str, **kwargs):
        '''
        this methods always need to be implemented
        called in trainer.py
        encoders are saved like TwoLlama, the downscaler weights go to output_dir/downscaler.pt
        '''
        self.config.save_pretrained(output_dir)
        state_dict =kwargs.get("state_dict", None)
        assert(state_dict!=None)

        state_dict_scaler = {k:v for k,v in state_dict.items() if k.startswith(self.downscaler_prefixes)}
        torch.save(state_dict_scaler,os.path.join(output_dir,self.downscaler_file))

        if self.config.sep:
            '''
            save doc and query model in seperate sub folder
            '''
            prefix = 'doc_encoder.'
            state_dict_doc = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}  # trim prefix string from the key string
            self.doc_encoder.save_pretrained(os.path.join(output_dir,"doc_model"),state_dict=state_dict_doc)

            prefix = 'q_encoder.'
            state_dict_query = {k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}  # trim prefix string from the key string
            self.q_encoder.save_pretrained(os.path.join(output_dir,"query_model"),state_dict=state_dict_query)
        else:
            prefix = 'model.'
            state_dict = {k:v for k,v in state_dict.items() if k not in state_dict_scaler}
            assert all(k.startswith(prefix) for k in state_dict.keys()), list(state_dict.keys())
            state_dict = {k[len(prefix):]: v for k, v in state_dict.items()}
            self.model.save_pretrained(os.path.join(output_dir,"model"),state_dict=state_dict)

    def load_downscaler(self,output_dir:str,required:bool=False):
        '''
        output_dir is a LlamaScaler checkpoint or a train_downscale_emb.py output.
        a TwoLlama checkpoint (e.g. a trained repllama) has no downscaler.pt, then the downscaler stays randomly initialized,
        unless required (an explicit downscaler_path).
        a single downscaler ("downscaler.") is copied to both doc_downscaler and q_downscaler when sep
        '''
        path = os.path.join(output_dir,self.downscaler_file)
        if not os.path.isfile(path):
            if required:
                raise FileNotFoundError(f"downscaler_path {output_dir} has no {self.downscaler_file}")
            print(f"no {self.downscaler_file} in {output_dir}, downscaler is randomly initialized",flush=True)
            return
        state_dict = torch.load(path,map_location="cpu")
        prefix = 'downscaler.'
        if self.config.sep and all(k.startswith(prefix) for k in state_dict):
            state_dict = {p+k[len(prefix):]: v for k, v in state_dict.items() for p in ('doc_downscaler.','q_downscaler.')}
        missing, unexpected = self.load_state_dict(state_dict,strict=False)
        assert len(unexpected)==0, unexpected
        missing = [k for k in missing if k.startswith(self.downscaler_prefixes)]
        assert len(missing)==0, f"downscaler weights not in {path}: {missing}"
        print(f"loaded downscaler from {output_dir}",flush=True)

    @staticmethod
    def _apply_downscaler_config(model_config:LlamaScalerConfig,downscaler_path:str):
        '''
        a downscaler from train_downscale_emb.py was trained on l2-normalized embeddings, and fixes out_dim
        '''
        path = os.path.join(downscaler_path,"downscaler_config.json")
        if not os.path.isfile(path):
            return
        with open(path) as f:
            downscaler_config = json.load(f)
        if model_config.out_dim is not None and model_config.out_dim != downscaler_config['out_dim']:
            raise ValueError(f"out_dim {model_config.out_dim} does not match the downscaler in {downscaler_path}: {downscaler_config['out_dim']}")
        model_config.out_dim = downscaler_config['out_dim']
        model_config.normalize_input = downscaler_config.get('normalized_input',False)

    @classmethod
    def _load_config(cls,output_dir:str,**kwargs):
        '''
        freeze_encoder from kwargs always wins since it is a training choice,
        out_dim from kwargs only fills a missing value (TwoLlama checkpoint), otherwise it has to match downscaler.pt
        '''
        model_config = LlamaScalerConfig.from_pretrained(output_dir)
        if kwargs.get('freeze_encoder',None) is not None:
            model_config.freeze_encoder = kwargs['freeze_encoder']
        if model_config.out_dim is None:
            model_config.out_dim = kwargs.get('out_dim',None)
        if kwargs.get('downscaler_path',None):
            cls._apply_downscaler_config(model_config,kwargs['downscaler_path'])
        return model_config

    @classmethod
    def from_pretrained(cls, output_dir: str, **kwargs):
        '''
        this is called in repllama.py
        output_dir can be a LlamaScaler or a TwoLlama checkpoint
        downscaler_path (kwargs): initialize the downscaler from there (e.g. train_downscale_emb.py output) instead of output_dir
        '''
        downscaler_path = kwargs.get('downscaler_path',None)
        if os.path.isdir(os.path.join(output_dir,"doc_model")) and os.path.isdir(os.path.join(output_dir,"query_model")):
            model_config = cls._load_config(output_dir,**kwargs)
            model = cls(sep=True,model_name_doc=os.path.join(output_dir,"doc_model"), \
                        model_name_query=os.path.join(output_dir,"query_model"),config=model_config)
            model.load_downscaler(downscaler_path or output_dir,required=bool(downscaler_path))
        elif os.path.isdir(os.path.join(output_dir,"model")):
            model_config = cls._load_config(output_dir,**kwargs)
            model = cls(sep=False,model_name_doc = os.path.join(output_dir,"model"),config=model_config)
            model.load_downscaler(downscaler_path or output_dir,required=bool(downscaler_path))
        else:
            '''
            fetch from remote, downscaler is randomly initialized unless downscaler_path
            '''
            sep = kwargs.get('sep',False)
            model_config = LlamaScalerConfig(sep=sep,doc_layers=kwargs.get('doc_layers',None),query_layers=kwargs.get('query_layers',None),
                                             freeze_encoder=kwargs.get('freeze_encoder',None),out_dim=kwargs.get('out_dim',None))
            if downscaler_path:
                cls._apply_downscaler_config(model_config,downscaler_path)
            model = cls(sep,model_name_doc=output_dir,model_name_query=kwargs.get('model_name_query',None),config=model_config)
            if downscaler_path:
                model.load_downscaler(downscaler_path,required=True)
        return model

    def enable_input_require_grads(self):
        if self.config.sep:
            self.q_encoder.enable_input_require_grads()
            self.doc_encoder.enable_input_require_grads()
        else:
            self.model.enable_input_require_grads()

    def gradient_checkpointing_enable(self, **kwargs):
        '''
        called by DualRepLLaMA.gradient_checkpointing_enable / the HF Trainer
        '''
        if self.config.sep:
            self.q_encoder.gradient_checkpointing_enable(**kwargs)
            self.doc_encoder.gradient_checkpointing_enable(**kwargs)
        else:
            self.model.gradient_checkpointing_enable(**kwargs)

    def set_pad_token_id(self,token_id):
        '''
        set pad token to the model below only if the pad_token_id is None
        '''
        if self.config.sep:
            if self.q_encoder.config.pad_token_id is None:
                self.q_encoder.config.pad_token_id = token_id
            if self.doc_encoder.config.pad_token_id is None:
                self.doc_encoder.config.pad_token_id = token_id
        else:
            if self.model.config.pad_token_id is None:
                self.model.config.pad_token_id = token_id

    def peft_model(self,peft_config:LoraConfig,peft_doc=True, peft_query = True):
        '''
        only the encoders get lora (skipped if freeze_encoder), the downscalers stay fully trainable
        '''
        if self.config.freeze_encoder:
            print("encoder is frozen, skip lora, only the downscaler will be trained",flush=True)
            return
        if self.config.sep:
            if peft_doc:
                self.doc_encoder = self._add_lora(self.doc_encoder,peft_config,"doc encoder")
            if peft_query:
                self.q_encoder = self._add_lora(self.q_encoder,peft_config,"query encoder")
        else:
            if peft_doc:
                self.model = self._add_lora(self.model,peft_config,"encoder")

    @staticmethod
    def _add_lora(encoder,peft_config:LoraConfig,name:str):
        '''
        an encoder loaded from a lora adapter (load_llama) keeps training that adapter instead of stacking a new one
        '''
        if isinstance(encoder,PeftModel):
            assert any(p.requires_grad for n, p in encoder.named_parameters() if 'lora_' in n), f"the lora adapter of {name} is not trainable"
            print(f"{name} continues training its loaded lora adapter",flush=True)
            return encoder
        print(f"{name} will use lora training",flush=True)
        return get_peft_model(encoder,peft_config)
