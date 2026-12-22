import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace
net=SimpleNamespace(batch=128,epochs=40,device="cuda" if torch.cuda.is_available() else "cpu")
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = True
torch.set_num_threads(2)


class WholeEEG(nn.Module):
    """Shared architecture, separate models. Input is a three-second waveform."""

    def __init__(self, n):
        super().__init__()
        self.temporal = nn.Conv2d(1, 16, (1, 63), stride=(1, 2), padding=(0, 31), bias=False)
        self.spatial = nn.Conv2d(16, 32, (22, 1), bias=False)
        self.bn = nn.BatchNorm2d(32)
        self.pool = nn.AvgPool2d((1, 45), stride=(1, 10))
        self.classify = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(32 * 34, n))

    def forward(self, x):
        # Since both convolutions are linear, combine their weights before applying to the trials.
        W = (
            self.spatial.weight[..., 0].transpose(1, 2).reshape(32 * 22, 16)
            @ self.temporal.weight[:, 0, 0, :]
        )
        x = nn.functional.conv1d(x[:, 0].contiguous(), W.view(32, 22, 63), stride=2, padding=31)
        x = self.bn(x.unsqueeze(2))
        x = self.pool(x.square()).clamp_min(1e-6).log()
        return self.classify(x)



whole=WholeEEG
@torch.no_grad()
def infer(model, xt):
    pred=torch.cat([model(t) for t in xt.split(net.batch)])
    assert torch.isfinite(pred).all()
    return pred.argmax(1).cpu().numpy()
net.infer=infer

def bases():
    lag=np.subtract.outer(np.arange(63),np.arange(63))
    k=lambda f:2*f/250*np.sinc(2*f*lag/250)
    lam,u=np.linalg.eigh(k(30)-k(13))
    V=u[:,lam>.5]
    return V@V.T,lam[lam>.5]
def projection(device):
    p,ev=bases()
    P=torch.tensor(p,device=device,dtype=torch.float32)
    mask=(torch.arange(32,device=device)[:,None]%22==torch.arange(22,device=device)[None,:])[:,None,:,None]
    @torch.no_grad()
    def project(model,mode,initial=False):
        if 'B' in mode:
            t=model.temporal.weight
            t.copy_((t.reshape(16,63)@P).reshape_as(t))
            if initial:t.mul_((63/len(ev))**.5)
        if 'D' in mode:
            m=model.spatial.weight;m.mul_(mask)
            if initial:m.mul_(22**.5)
        if 'T' in mode:
            w=model.classify[-1].weight
            b=w.reshape(len(w),32,34)
            b.copy_(b.mean(-1,keepdim=True).expand_as(b))
    return project
def fit72(x_train,y_train,n,mode,seed):
    torch.manual_seed(seed)
    if net.device=='cuda':torch.cuda.manual_seed_all(seed)
    model=whole(n).to(net.device,memory_format=torch.channels_last)
    proj=projection(net.device)
    proj(model,mode,True)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    lr=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=net.epochs,eta_min=.0001)
    lossfn=torch.nn.CrossEntropyLoss()
    y=torch.tensor(y_train,device=net.device,dtype=torch.long)
    model.train()
    for e in range(net.epochs):
        order=torch.randperm(len(y),device=net.device)
        for ix in order.split(net.batch):
            opt.zero_grad(set_to_none=True)
            pred=model(x_train.index_select(0,ix));loss=lossfn(pred,y[ix])
            loss.backward();opt.step()
            proj(model,mode)
        lr.step()
    model.eval()
    return model
def train72(x,y,z,n,mode,seed):
    a=torch.tensor(x,device=net.device).unsqueeze(1)
    sd,mu=torch.std_mean(a,dim=(0,3),correction=0,keepdim=True);sd=sd.clamp_min(1e-6)
    model=fit72((a-mu)/sd,y,n,mode,seed)
    b=torch.tensor(z,device=net.device).unsqueeze(1)
    return net.infer(model,(b-mu)/sd)



class TemporalNet(nn.Module):
    """Temporal convolution stack. Global first and second moment summaries, 9 logits."""

    def __init__(self, n):
        super().__init__()
        self.z = nn.Sequential(
            nn.Conv1d(22, 48, 31, stride=3, padding=15, bias=False),
            nn.BatchNorm1d(48),
            nn.ELU(),
            nn.AvgPool1d(3, 2, 1),
            nn.Conv1d(48, 64, 11, stride=2, padding=5, bias=False),
            nn.BatchNorm1d(64),
            nn.ELU(),
            nn.Conv1d(64, 64, 7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ELU(),
        )
        self.head = nn.Sequential(nn.BatchNorm1d(128), nn.Dropout(0.35), nn.Linear(128, n))

    def forward(self, x):
        z = self.z(x[:, 0])
        return self.head(torch.cat((z.mean(2), z.square().mean(2).clamp_min(1.0e-6).log()), 1))



