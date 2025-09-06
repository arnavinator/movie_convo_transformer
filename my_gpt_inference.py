import torch
import torch.nn as nn
from torch.nn import functional as F
import chardet
from collections import Counter
import time

##########################
### Global Hyperparams
##########################
batch_size = 32       # how many independent sequences will we process in parallel?
block_size = 180      # what is the maximum context length for predictions?
n_embd = 96           # token embedding size 
n_head = 6            # number of heads in each MultiHeadAttention
n_tblocks = 8         # number of TBlocks we have replicated
dropout = 0.0         # percentage of nodes to dropout ins each dropout layer

learning_rate = 5e-4  # what is our Adam optim learning rate?
max_iters = 20_000    # how many iters will we train?
eval_interval = 250   # how often do we estimate loss during training?
eval_iters = 200      # how many batches will we use to estimate loss? 

device = "cpu"        # CPU ends up being faster than MPS in this case (probs due to small memory movement latency) ...


##########################
### Data Pre-processing
##########################
# Read a chunk of the file as raw bytes
raw = open('movie_lines.txt', 'rb').read(1_000_000)
guess = chardet.detect(raw)

# process input txt as list of strings (one per newline)
with open('movie_lines.txt', 'r', encoding=guess['encoding']) as f:
  movie_lines_dataset = f.readlines()

# remove metadata that is not of interest, keep only name and content
processed_lines = []
for line in movie_lines_dataset:
  parts = line.strip().split(" +++$+++ ")
  if parts[-2].isupper():  # names are always all caps
    name, utterance = parts[-2], parts[-1]  # last item is content, second to last item is name
    processed_lines.append(f"{name}: {utterance}")

in_count = len(movie_lines_dataset)
out_count = len(processed_lines)
lines_str = "\n".join(processed_lines)

# only keep chars that show up at least 150 times 
freq = Counter(lines_str)
sorted_freq_list = sorted(dict(freq).items(), key=lambda item: item[1], reverse=True)
sorted_freq_dict = dict(sorted_freq_list)
char_to_filter = [k for k,v in sorted_freq_dict.items() if v < 150]

# remove lines which have the char that was filtered out
processed_lines_refined = []
for line in processed_lines:
  if not any(char in line for char in char_to_filter):
    processed_lines_refined.append(line)

lines_str = "\n".join(processed_lines_refined)
lines_str = lines_str.replace('–', '-')  # clean up different dash encodings
lines_str = lines_str.replace('—', '-')  # clean up different dash encodings
chars = sorted(list(set(lines_str)))
vocab_size = len(chars)

# create a mapping from characters to integers
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }
encode = lambda s: [stoi[c] for c in s] # encoder: take a string, output a list of integers
decode = lambda l: ''.join([itos[i] for i in l]) # decoder: take a list of integers, output a string

# let's now encode the entire text dataset and store it into a torch.Tensor
data = torch.tensor(encode(lines_str), dtype=torch.long)

# Let's now split up the data into train and validation sets
n = int(0.9*len(data)) # first 90% will be train, rest val
train_data = data[:n]
val_data = data[n:]

##########################
### Model Definition
##########################
# Notation:
#   Let B   === "Batch"
#   Let T   === "Time" (aka sequence length)
#   Let NH  === "Number of Attention Heads" (for Multi-Head Attention)
#   Let C   === "Token Embedding Size"
#   Let HS  === "Head Size" (Embedding size for induvidual Self Attention Head)
#   Let N_S === "Number of Shared Experts" for Feed Forward Network
#   Let N_R === "Number of Routed Experts" for Feed Forward Network
#   Let K_R === "Number of Selected Routed Experts" for Top-K routing out of N_R experts within Feed Forward Network

# Apply Rotary Position Embeddings (RoPE) across a (B,T,NH,C) tensor
class MHA_RoPE(nn.Module):
    def __init__(self, head_size, max_context_len, base=10_000):
        super().__init__()
        assert head_size % 2 == 0, f"{head_size=} should be even."
        half = head_size // 2
        inv_freq = base ** (-2 * torch.arange(half) / head_size )   # (half, )
        positions = torch.arange(max_context_len).unsqueeze(1)      # (T, 1)
        angles = positions * inv_freq.unsqueeze(0)                  # (T, 1) * (1, half) --> (T,half) ... this is all possible thetas
        self.register_buffer('sin', angles.sin().view(1,max_context_len,1,half))      # (1, T, half)
        self.register_buffer('cos', angles.cos().view(1,max_context_len,1,half))      # (1, T, half)

    def forward(self, x):
        B, T, n_h, head_size = x.shape

        x_e, x_o = x[:,:,:,0::2], x[:,:,:,1::2]       # (B,T,n_h,half)... split into even rows and odd rows
        
        cos = self.cos[:,:T,:,:]  
        sin = self.sin[:,:T,:,:]

        # element-wise mult for (T,half)*(T,half)
        #   entire even row x_e[b,t,:] is a mix of the row i and row i+1 for even i
        #   entire odd  row x_o[b,t,:] is a mix of the row i and row i+1 for even i
        e_rot = x_e * cos - x_o * sin   # (B,T,n_h,half) * (1,T,1,half) = (B,T,n_h,half)
        o_rot = x_e * sin + x_o * cos   # (B,T,n_h,half) * (1,T,1,half) = (B,T,n_h,half)

        out = torch.empty_like(x)
        out[:,:,:, 0::2] = e_rot
        out[:,:,:, 1::2] = o_rot
        return out   # (B,T,n_h,head_size)

# Perform Multi-Head Decoder-Only Cross Self-Attention
class RoPEMultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.NH = num_heads
        self.HS = head_size
        self.scale = head_size ** -0.5
        self.qkv = nn.Linear(n_embd, 3*num_heads*head_size, bias=False)
        self.RoPE = MHA_RoPE(head_size, block_size)
        self.register_buffer("tril", ~torch.tril(torch.ones(1,1,block_size, block_size, dtype=torch.bool)))
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout_sa = nn.Dropout(dropout)
        self.dropout_proj = nn.Dropout(dropout)

    def forward(self, x):
        B,T,C = x.shape
        NH = self.NH
        HS = self.HS
        
        # generate Q,K,V
        qkv = self.qkv(x)   # (B,T,C) --> (B,T,3*NH*HS)
        q, k, v = torch.chunk(qkv, 3, dim=-1)  # (B,T,3*NH*HS) --> 3 x (B,T,NH*HS)
        
        # Apply MHA_RoPE to Q and K
        q = self.RoPE(q.view(B,T,NH,HS))  # (B,T,NH*HS) --> (B,T,NH,HS)
        k = self.RoPE(k.view(B,T,NH,HS))  # (B,T,NH*HS) --> (B,T,NH,HS)
        v = v.view(B,T,NH,HS)             # (B,T,NH*HS) --> (B,T,NH,HS)

        # Self-Attention
        q = q.permute(0,2,1,3) # (B,T,NH,HS) --> (B,NH,T,HS)
        v = v.permute(0,2,1,3) # (B,T,NH,HS) --> (B,NH,T,HS)
        k = k.permute(0,2,3,1) # (B,T,NH,HS) --> (B,NH,HS,T)
        wei = (q @ k) * self.scale  # (B,NH,T,HS) @ (B,NH,HS,T) --> (B,NH,T,T)
        wei = wei.masked_fill(self.tril[:,:,:T, :T], float('-inf'))  # (B,NH,T,T)
        wei = F.softmax(wei, dim=-1)  # decoder-only mask
        wei = self.dropout_sa(wei)
        out = wei @ v # (B,NH,T,T) @ (B,NH,T,HS) --> (B,NH,T,HS)
        
        out = out.permute(0,2,1,3).contiguous() # (B,NH,T,HS) --> (B,T,NH,HS)
        out = out.view(B,T,NH*HS) # (B,NH,T,HS) --> (B,T,C)
        
        # Proj
        out = self.proj(out)          # (B,T,C) --> (B,T,C)
        out = self.dropout_proj(out)
        
        return out

# Mixture of Experts Feed Forward Network
class MoEFeedForward(nn.Module):    
    def __init__(
        self,
        n_embd: int = n_embd,
        ffn_hidden_dim: int = n_embd*4,
        N_S: int = 1,
        N_R: int = 10,
        K_R: int = 2,
        bias_update_speed: float = 0.001,
        bias_update_iter_thresh: int = 9500,  # should be ~95% of max_iters
        balance_loss_alpha: float = 0.0001
    ):
        super().__init__()
        self.n_embd = n_embd
        self.ffn_hidden_dim = ffn_hidden_dim
        self.N_S = N_S
        self.N_R = N_R
        self.K_R = K_R
        self.bias_update_speed = bias_update_speed
        self.bias_update_iter_thresh = bias_update_iter_thresh
        self.balance_loss_alpha = balance_loss_alpha
        
        # Shared experts - always activated for every token
        self.shared_experts = nn.ModuleList([
            self._create_ffn_expert() for _ in range(N_S)
        ])
        
        # Routed experts - selectively activated based on routing
        self.routed_experts = nn.ModuleList([
            self._create_ffn_expert() for _ in range(N_R)
        ])
        
        # Gating network: maps token embeddings to expert affinities
        #   each row is “centroid vector” e_i, s.t. self.gate(C) --> (N_R) affinities 
        self.gate = nn.Linear(n_embd, N_R)
        
        # Bias terms for auxiliary-loss-free load balancing
        # These are dynamically adjusted during training to balance expert loads
        self.register_buffer('expert_bias', torch.zeros(N_R))
        
        # For tracking expert usage statistics during training
        self.register_buffer('expert_usage_count', torch.zeros(N_R))
        self.register_buffer('total_tokens_processed', torch.tensor(0))
        
    def _create_ffn_expert(self):
        return nn.Sequential(
            nn.Linear(self.n_embd, self.ffn_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.ffn_hidden_dim, self.n_embd)
        )
    
    def _compute_routing_weights(self, x: torch.Tensor):
        B, T, _ = x.shape
        
        # Compute raw affinity scores using sigmoid, ie s_{i,t} == raw_scores
        raw_scores = torch.sigmoid(self.gate(x))  # (B,T,C)-->(B,T,N_R)
        
        # Add bias terms for auxiliary-loss-free load balancing
        # Bias is only used for routing, not for gating weights
        # (B,T,N_R) + (1,1,N_R) == (B,T,N_R)
        biased_scores = raw_scores + self.expert_bias.unsqueeze(0).unsqueeze(0)
        
        # Select top-K experts across N_R dim ([0] is largest)
        # both outputs have shape (B,T,K_R)
        topk_weights, topk_indices = torch.topk(biased_scores, self.K_R, dim=-1)

        # final gating weights g_{i,t}
        # FFN output is still derived from the original s_{i,t} (not biased) --> gather using top indices
        selected_raw_scores = torch.gather(raw_scores, -1, topk_indices)  # (B,T,K_R)
        gating_weights = selected_raw_scores / (torch.sum(selected_raw_scores, dim=-1) + 1e-8).view(B,T,1) # (B,T,K_R)
        
        # Alternate: exponential competition (sigmoid + softmax norm) instead of 
        #   more uniform competition (sigmoid + standard norm)
        # # picks out the indices indicated by topk_indices from raw_scores along the N_R dim
        # selected_raw_scores = torch.gather(raw_scores, -1, topk_indices)
        # gating_weights = F.softmax(selected_raw_scores, dim=-1)  # (B,T,K_R)

        return gating_weights, topk_indices, raw_scores
    
    def _compute_balance_loss(self, topk_indices: torch.Tensor, raw_scores: torch.Tensor):
        B, T, K_R = topk_indices.shape
        balance_loss = torch.tensor(0., device=topk_indices.device)

        # determine P_i, where element (b,n) is probability mass assigned to expert n in the batch b
        # s'_i,t: Normalize scores across experts for each token 
        normalized_scores = raw_scores / (raw_scores.sum(dim=-1) + 1e-8).unsqueeze(-1)  # (B,T,N_R) --> (B,T,N_R) 
        # sum over T-dim and then divide by T
        P_i = normalized_scores.mean(dim=1)    # (B,T,N_R) --> (B,N_R)

        # determine f_i, where element (b,n) is the normalized count of the expert n being chosen for batch b
        #   if all experts are uniformly chosen, then f_i[b,n] ~ 1
        # given topk_indices (B,T,K_R), we want to calculate Frequency of “top‑K” selection 
        #   and sum along the T-dim, such that the end result is (B,N_R)
        # this can be done most efficiently with scatter-add (scatter across rows, indices tell where to add 1)
        #
        # # slightly less efficient
        # counts = torch.zeros((B*T,self.N_R), device=topk_indices.device, dtype=topk_indices.dtype)
        # counts = counts.scatter_add_(dim=1, index=topk_indices.view(-1,K_R), src=torch.ones_like(topk_indices.view(-1,K_R))) # (B,T,N_R)
        # counts = counts.view(B,T,self.N_R).sum(dim=1)  # (B,T,N_R) --> (B,N_R)
        # 
        # lower memory, no second sum stage
        counts = torch.zeros((B,self.N_R), device=topk_indices.device, dtype=topk_indices.dtype)
        counts.scatter_add_(1, index=topk_indices.view(B,-1), src=torch.ones_like(topk_indices.view(B,-1)))  # (B,N_R)
        f_i = counts * (self.N_R / (K_R * T))  # normalize the average count (1/T) by (N_R/K_R) 

        # balance loss is high if f_i is large (popular expert after top-K) and P_i is large (unbiased probable expert)
        #   adding this to our loss term encourages that an expert is not overly favored (same goal as bias-based load balancing)
        balance_loss = (f_i * P_i).sum(dim=1)  # (B,N_R)*(B,N_R) --> sum(B,N_R) --> (B,)
        
        # average across batch dim to create scalar for backprop
        return self.balance_loss_alpha * balance_loss.mean()
       
    def _update_expert_bias(self, expert_indices: torch.Tensor):
        B, T, K_R = expert_indices.shape
        total_tokens = B * T
        
        # Count how many times each expert was selected in this batch
        expert_counts = torch.zeros_like(self.expert_bias) # (N_R,)
        for i in range(self.N_R):
            expert_counts[i] = (expert_indices == i).sum().float()
        
        # Update running statistics
        self.expert_usage_count += expert_counts  # (N_R,)
        self.total_tokens_processed += total_tokens # (1,)
        
        # Compute expected load per expert (uniform distribution)
        expected_load = total_tokens * self.K_R / self.N_R
        
        # Normalized actual_load 
        norm_load_diff = (expert_counts - expected_load) / (expected_load + 1e-8)
        
        # Update bias: decrease for overloaded experts, increase for underloaded ones        
        bias_update = -self.bias_update_speed * norm_load_diff
        
        self.expert_bias += bias_update
    
    def forward(self, x: torch.Tensor, curr_train_iter_num=None):
        B, T, C = x.shape
        
        # Process through shared experts (always activated)
        shared_output = x  # (B,T,C)
        for expert in self.shared_experts:
            shared_output = shared_output + expert(x) # (B,T,C)
        
        # Compute routing for routed experts
        gating_weights, expert_indices, raw_scores = self._compute_routing_weights(x)  # (B,T,K_R), (B,T,K_R), (B,T,N_R)
        
        # Update expert bias for load balancing (during training)
        if curr_train_iter_num:
            if self.training and curr_train_iter_num < self.bias_update_iter_thresh:
                self._update_expert_bias(expert_indices)
        
        x_flat = x.view(-1, C)                      # (B*T, C)
        routed_output = torch.zeros_like(x_flat)    # (B*T, C)
        
        # Flatten the expert indices and weights for easier processing
        expert_indices_flat = expert_indices.view(-1, self.K_R)  # (B*T, K_R)
        gating_weights_flat = gating_weights.view(-1, self.K_R)  # (B*T, K_R)
        
        # dispatch tensor: expand x=(B*T,C) --> (B*T*K_R,C), so that expert_mask can choose tokens
        dispatch_tokens = x_flat.unsqueeze(1).expand(-1, self.K_R, -1).contiguous()  # (B*T, C) --> (B*T, K_R, C)
        dispatch_tokens = dispatch_tokens.view(-1, C)  # (B*T*K_R, C)
        
        # Create expert assignment indices
        expert_assignments = expert_indices_flat.view(-1)  # (B*T*K_R)
        
        # Create weights for each assignment
        assignment_weights = gating_weights_flat.view(-1)  # (B*T*K_R)
        
        # Process each expert's assigned tokens in batches
        for expert_idx in range(self.N_R):
            # Find all assignments for this expert
            expert_mask = expert_assignments == expert_idx  # (B*T*K_R,) boolean
            
            # if there is any True in expert_mask
            if expert_mask.any():
                # Get tokens / gating weights assigned to this expert
                expert_tokens = dispatch_tokens[expert_mask]  # (B*T*K_R, C) --> (num_expert_matched, C)
                expert_weights = assignment_weights[expert_mask]  # (B*T*K_R,) --> (num_expert_matched,)
                
                # Process all tokens for this expert at once
                expert_outputs = self.routed_experts[expert_idx](expert_tokens)  # (num_expert_matched, C) --> (num_expert_matched, C)
                
                # Apply weights
                weighted_outputs = expert_outputs * expert_weights.unsqueeze(-1)  # (num_expert_matched, C)*(num_expert_matched, 1) --> (num_expert_matched, C)
                
                # Map back to original token positions
                assignment_indices = torch.where(expert_mask)[0]  # (num_expert_matched,), indices where expert_mask is True
                # Every row in original_token_indices tells an idx \in B*T to pick (each row repeats same idx C times)
                original_token_indices = (assignment_indices//self.K_R).unsqueeze(-1).expand(-1, C)  # (num_expert_matched,) --> (num_expert_matched, C)
                
                # Add row of weighted_outputs to a row of routed_output based on original_token_indices
                    # for c \in C, routed_output[row original_token_indices[i,c], c] += weighted_outputs[i,c] 
                    #   in other words, original_token_indices[i,c] tells which row of routed_output to add to
                    #   while weighted_outputs[i,c] is the value added
                    # since original_token_indices[i,a] == original_token_indices[i,b] for any a,b \in C, the
                    # end effect is given idx == original_token_indices[i,0], routed_output[idx,:] += weighted_outputs[i,:]
                # weighted_outputs=(num_expert_matched,C), original_token_indices=(num_expert_matched,C)
                routed_output.scatter_add_(dim=0, index=original_token_indices, src=weighted_outputs)   # scatter across cols (dim=0)
        
        routed_output = routed_output.view(B, T, C)  # (B*T,C) --> (B,T,C)
        
        final_output = shared_output + routed_output
        
        if self.training:
            balance_loss = self._compute_balance_loss(expert_indices, raw_scores)
        else:
            balance_loss = torch.tensor(0., device=expert_indices.device)
        return final_output, balance_loss

# Transformer Block (MHA Self-Attention + Feed Forward Network)    
class TBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head   # n_head must cleanly divide n_embd, otherwise architecture won't work!
        self.sa = RoPEMultiHeadAttention(n_head, head_size)    # n_head Self-Attention Heads
        self.ffwd = MoEFeedForward(bias_update_iter_thresh=int(0.95*max_iters))
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        
    def forward(self, x, curr_train_iter_num):
        # add LayerNorm before Multi-Head
        x = self.sa(self.ln1(x)) + x  
        
        # add LayerNorm before Feed-Forw
        ffn_out, aux_balance_loss = self.ffwd(self.ln2(x), curr_train_iter_num)   
        x = ffn_out    # MoEFeedForward already has residual connection built into it 
        
        return x, aux_balance_loss

# Model Instantiation (Embedding Table + TBlocks + LM Head)
class BigramLanguageModel(nn.Module):  
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)  
        # have TBlock replicated n_tblocks times, and move final LayerNorm out of the Block
        self.tblocks = nn.ModuleList([TBlock(n_embd, n_head) for _ in range(n_tblocks)])
        self.ln_final = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        
    def forward(self, idx, targets=None, curr_train_iter_num=None):  
        batch_l, block_l = idx.shape
        x = self.token_embedding_table(idx)     # (batch_l, block_l, n_embd)
        
        # Accumulate balance losses from all transformer blocks
        total_balance_loss = torch.tensor(0.0, device=x.device)
        
        for block in self.tblocks:
            x, aux_balance_loss = block(x, curr_train_iter_num)
            total_balance_loss += aux_balance_loss
            
        x = self.ln_final(x)
        logits = self.lm_head(x)            # logits.shape = (batch_l, block_l, vocab_size)
        if targets is None:
          total_loss = None
        else:
          batch_l, block_l, vocab_l = logits.shape
          logits = logits.view(batch_l*block_l, vocab_l)  
          targets = targets.view(batch_l*block_l)     
          ce_loss = F.cross_entropy(logits, targets)  # ({(B,vocab_l), (B,)}) --> (1,) ... sums along all Batches
          total_loss = ce_loss + total_balance_loss
        
        return logits, total_loss
    

    def generate(self, idx, max_new_tokens, decode_fn=None, print_realtime=False):
        self.eval()
        
        # If real-time printing is enabled, print the initial context
        if print_realtime and decode_fn:
            initial_text = decode_fn(idx[0].tolist())
            print(initial_text, end='', flush=True)
        
        for _ in range(max_new_tokens):
            # since we concatenate idx to the end each iteration, ensure we provide block_size indices only
            idx_cond = idx[:, -block_size:]
            # get the predictions
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            
            # Print the new token in real-time if requested
            if print_realtime and decode_fn:
                new_token_text = decode_fn(idx_next[0].tolist())
                print(new_token_text, end='', flush=True)
        
        if print_realtime:
            print()  # Add newline at the end
        
        return idx


##########################
### Load trained model
##########################
save_path = "bigram_lm_weights_2025Y_8M_1D_22H_11m.pth"
loaded_model = BigramLanguageModel().to(device)
state_dict = torch.load(save_path, map_location=device)
loaded_model.load_state_dict(state_dict)
loaded_model.eval()

torch.manual_seed(12079658)

print("--- SAMP 1 (Realtime) ---")
context = encode("ARNAV: Wow, DeepSeek R1 architecture from scratch? Not bad!")
context = torch.tensor(context, dtype=torch.long, device=device).view(1, -1)
t0 = time.time()
out = loaded_model.generate(context, max_new_tokens=1000, decode_fn=decode, print_realtime=True)
t1 = time.time()
print(f"Time to generate: {t1-t0}")

print()

print("--- SAMP 2 (Static) ---")
context = torch.zeros((1, 1), dtype=torch.long, device=device)
t0 = time.time()
out = loaded_model.generate(context, max_new_tokens=1000, decode_fn=decode, print_realtime=False)
t1 = time.time()
print(decode(out[0].tolist()))
print(f"Time to generate: {t1-t0}")

print()

print("--- MODEL SUMMARY ---")
# function to create batch_size x/y
def get_batch(split):
    data = train_data if split == 'train' else val_data
    # generate batch_size # of random indices into our text tensor
    ix = torch.randint(len(data) - block_size, (batch_size,))
    # list of batch_size num of block_size-length tensors, stacked together to create (batch_size, block_size)
    x = torch.stack([data[i:i+block_size] for i in ix])  
    # same as x, but i+1 : block_size+1
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y

# function to estimate loss by averaging over many batches
@torch.no_grad()   # no need to track grad when calculating loss for a given batch (no backprop) 
def estimate_loss():
    out = {}
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = loaded_model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    return out

# print loss
losses = estimate_loss()
print(f"Train loss {losses['train']:.4f},  Validation loss {losses['val']:.4f}")

# print total and activated params
optimizer = torch.optim.SGD(loaded_model.parameters(), lr=1e-2, momentum=0.9)
for step in range(1): 
    loaded_model.train()
    xb, yb = get_batch('train')
    logits, loss = loaded_model(xb[0][0].view(1,1), yb[0][0].view(1,1), step)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    # gradient based method to determine total parameters
    activated = sum(p.numel() for p in loaded_model.parameters() 
                    if (p.grad is not None and p.grad.abs().sum() > 0))
    total = sum(p.numel() for p in loaded_model.parameters())
    print(f"{total} total parameters, {activated} activated parameters for single token.")
