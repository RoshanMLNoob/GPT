import torch

#Taking out the data
data_f = r"C:\Users\rosha\OneDrive\Desktop\Python_ML\Machine_Learning_Practice_Projects\GPT\Making_GPT_Andrej_Karpov\input.txt"
with open(data_f , 'r' , encoding='utf-8') as f:
    txt = f.read()

#Dealing wtih vocabulary
vocab = sorted(list(set(txt)))
vocab_size = len(vocab)

#Tokenizer encoder-decoder
s2i = {ch:i for i,ch in enumerate(vocab)}
i2s = {i:ch for i,ch in enumerate(vocab)}

encode = lambda s: [s2i[ch] for ch in s]
decode = lambda E: "".join(i2s[i] for i in E)

#Tensored data
data = torch.tensor(encode(txt) , dtype=torch.long)

#Train Test Split
n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]

#====================================
#hyperparameters
device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.manual_seed(1337)
batch_size = 64 #How many seqs will we work with
block_size = 256 #max context length for preds
eval_iters = 200
eval_interval = 500
max_iters = 5000
lr = 3e-4
n_embd = 384
n_head = 6
n_layer = 6
dropout = 0.2
#==================================

def get_batch(split):
    #gen a small batch of data of inputs x and target y
    
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data)-block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x , y = x.to(device) , y.to(device)
    return x,y # size-> (batch,block)

xb, yb = get_batch("train")

import torch
import torch.nn as nn
from torch.nn import functional as F
torch.manual_seed(1337)


class Head(nn.Module):
    """One head Self Attention"""

    def __init__(self, head_size):
        super().__init__()

        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, T, C = x.shape
        K = self.key(x) #(B,T,C)
        Q = self.query(x) #(B,T,C)
        
        #Compute the attention scores ("affinities")
        wei = Q@K.transpose(-2,-1) * C**-0.5 # (B,T,C) @ (B,C,T) -> (B,T,T) divide by C to control var
        wei = wei.masked_fill(self.tril[:T,:T]==0, float('-inf')) #(B,T,T) {Makes ti a decoder block}
        wei = F.softmax(wei, dim=-1) #(B,T,T)
        wei = self.dropout(wei)

        #perform the weighted aggregation of the values
        V = self.value(x)
        out = wei @ V #(B,T,T) @ (B,T,C) -> (B,T,C)
        return out

class MultiHeadAttention(nn.Module):
    """multiple heads of self-attention running in paraller"""

    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd , n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out

class FeedForward(nn.Module):

    def __init__(self , n_embd):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_embd,4*n_embd) , nn.ReLU() , nn.Linear(4*n_embd,n_embd) , nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    """ Transformer block: communication followed by computation """

    def __init__(self, n_embd, n_head):
        #n_embd: embedding dimention, n_head: the number of heads wed like
        super().__init__()
        head_size = n_embd//n_head
        self.sa = MultiHeadAttention(n_head , head_size)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x

class BigramLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        #each token directly reads off the logits for the next token from a lookup table
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size , n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd , vocab_size)

    def forward(self, idx, targets=None):
        B,T = idx.shape
        
        #idx and targets are both (B,T) tensor of integers
        tok_emb = self.token_embedding_table(idx) # (B,T,C)
        pos_emb = self.position_embedding_table(torch.arange(T , device=device)) # (T,C)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) # (B,T,vocab_size)

        if targets is None:
            loss = 0
        else:
            B,T,C = logits.shape
            logits = logits.view(B*T,C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits , targets)
        
        return logits , loss

    def generate(self, idx, max_new_tokens):
        #idx is B,T array of indices in the current context
        for _ in range(max_new_tokens):
            #crop idx to the last block size tokens
            idx_Cond = idx[:, -block_size:]
            #gets preds
            logits , loss = self(idx_Cond)
            #focus on the last time step only
            logits = logits[:, -1 , :] # Becomes (B,C)
            #apply softmax to gets probs
            probs = F.softmax(logits , dim=-1) # (B,C)
            #sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1) #(B,1)
            #append sampled index to the running sequence
            idx = torch.cat((idx , idx_next) , dim=1) #(B, T+1)
        return idx

model = BigramLanguageModel().to(device)
logits , loss = model(xb,yb)
print(logits.shape)
print(loss)

idx = torch.zeros((1,1) , dtype=torch.long, device=device)
print(decode(model.generate(idx, max_new_tokens=100)[0].tolist()))

#Now lets train
optimizer = torch.optim.AdamW(model.parameters() , lr)

for epoch in range(1):
    for steps in range(max_iters):
        xb,yb = get_batch('train')

        logits, loss = model(xb,yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if steps+1 / 100 == 0:
            print(loss.item())
