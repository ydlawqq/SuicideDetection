from ..config import HFModelConfig, RNNModelConfig, ModelConfig
import hf, rnn
from adapters import HFModelAdapter, RNNAdapter

def build_tokenizer(cfg: ModelConfig, train_texts: list[str]):
    match cfg:
        case HFModelConfig():  
            return hf.build_tokenizer(cfg)              
        case RNNModelConfig(): 
            return rnn.build_tokenizer(cfg, train_texts)

def build_model(cfg: ModelConfig, tokenizer) -> nn.Module:
    match cfg:
        case HFModelConfig():  
            return hf.build_model(cfg, tokenizer)
        case RNNModelConfig(): 
            return rnn.build_model(cfg, tokenizer)

def build_adapter(cfg: ModelConfig) -> ModelAdapter:
    return HFModelAdapter() if isinstance(cfg, HFModelConfig) else RNNAdapter()
