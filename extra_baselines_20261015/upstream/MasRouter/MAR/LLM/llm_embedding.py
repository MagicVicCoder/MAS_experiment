import os
from sentence_transformers import SentenceTransformer
import torch

def get_sentence_embedding(sentence):
    model = SentenceTransformer(os.environ['EXTRA_SENTENCE_ENCODER'])
    embeddings = model.encode(sentence)
    return torch.tensor(embeddings)

class SentenceEncoder(torch.nn.Module):
    def __init__(self,device=None):
        super().__init__()
        self.device = device if device else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(os.environ['EXTRA_SENTENCE_ENCODER'],device=self.device)
        
    def forward(self, sentence):
        if len(sentence) == 0:
            return torch.tensor([]).to(self.device)
        embeddings = self.model.encode(sentence,convert_to_tensor=True,device=self.device)
        return embeddings