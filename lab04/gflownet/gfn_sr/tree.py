"""Preorder token generator with an LSTM forward policy and a unique predecessor."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OPS = ('+', '-', '*', '/', 'sqrt', 'log', 'exp', 'sin', 'cos', 'square')
ARITY = (2,2,2,2,1,1,1,1,1,1)
INVERSE = {'sqrt':'square','square':'sqrt','log':'exp','exp':'log'}


class Grammar:
    def __init__(self, variables, max_depth=4):
        self.tokens = OPS + tuple(variables) + ('C',)
        self.arity = ARITY + (0,)*(len(variables)+1)
        self.blank = len(self.tokens)
        self.max_depth = max_depth
        self.masks = {}

    def mask(self, parent, depth, right, trig):
        key = parent, depth, right, trig
        if key in self.masks:
            return self.masks[key]
        mask = np.ones(self.blank, dtype=bool)
        if depth == self.max_depth:
            mask[:len(OPS)] = False
        if trig:
            mask[7:9] = False
        if parent != self.blank:
            mask[-1] = right and self.arity[parent] == 2
            inverse = INVERSE.get(self.tokens[parent])
            if inverse:
                mask[self.tokens.index(inverse)] = False
        self.masks[key] = mask
        return mask


class Policy(nn.Module):
    def __init__(self, grammar, width=250):
        super().__init__()
        self.grammar = grammar
        n = grammar.blank
        self.lstm = nn.LSTM(2*(n+1), width, num_layers=2, batch_first=True)
        self.head = nn.Linear(width,n)
        self.log_z = nn.Parameter(torch.tensor(1.))

    def logits(self, context, hidden=None):
        onehot = F.one_hot(context,self.grammar.blank+1).flatten(-2).float()
        out, hidden = self.lstm(onehot,hidden)
        return self.head(out),hidden

    @torch.no_grad()
    def draw(self, batch):
        grammar = self.grammar
        blank = grammar.blank
        # A slot records the parent's token, the depth, the index of the left
        # sibling's root in the prefix (for a right child), and trig ancestry.
        stacks = [[(blank,0,-1,False)] for _ in range(batch)]
        prefixes = [[] for _ in stacks]
        contexts, masks, actions, alive = [], [], [], []
        hidden = None
        while any(stacks):
            context = np.full((batch,2),blank,dtype=np.int64)
            allowed = np.ones((batch,blank),dtype=bool)
            active = [bool(s) for s in stacks]
            slots = [s.pop() if s else None for s in stacks]
            for i,slot in enumerate(slots):
                if slot is None:
                    continue
                parent,depth,sibling,trig = slot
                context[i] = parent, prefixes[i][sibling] if sibling >= 0 else blank
                allowed[i] = grammar.mask(parent,depth,sibling>=0,trig)
            c,m = torch.from_numpy(context),torch.from_numpy(allowed)
            logits,hidden = self.logits(c[:,None],hidden)
            ids = torch.multinomial(logits[:,0].masked_fill(~m,-torch.inf).softmax(-1),1)[:,0]
            contexts.append(c); masks.append(m); actions.append(ids); alive.append(torch.tensor(active))
            for i,k in enumerate(ids.tolist()):
                if not active[i]:
                    continue
                _,depth,_,trig = slots[i]
                prefixes[i].append(k)
                inside = trig or grammar.tokens[k] in ('sin','cos')
                if grammar.arity[k] == 2:
                    stacks[i].append((k,depth+1,len(prefixes[i]),inside))
                if grammar.arity[k]:
                    stacks[i].append((k,depth+1,-1,inside))
        return [tuple(grammar.tokens[k] for k in p) for p in prefixes], tuple(
            torch.stack(seq,1) for seq in (contexts,masks,actions,alive))

    def log_forward(self, trace):
        context,mask,action,active = trace
        logits,_ = self.logits(context)
        logp = logits.masked_fill(~mask,-torch.inf).log_softmax(-1)
        chosen = logp.gather(-1,action.unsqueeze(-1)).squeeze(-1)
        return (chosen*active).sum(1)
