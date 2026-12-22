"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
class Local(nn.Module):
    def __init__(self):
        super().__init__()
        self.time=nn.Parameter(torch.zeros(24,63))
        nn.init.kaiming_uniform_(self.time,a=2)
        self.space=nn.Parameter(torch.randn(48,22,24)*0.04)
        self.bn=nn.BatchNorm1d(48)
        self.head=nn.Sequential(nn.Dropout(0.45),nn.Linear(48*7,4))
    def forward(self,x):
        kernel=(self.space.view(-1,24)@self.time).view(-1,22,63)
        v=fn.conv1d(x,kernel,stride=2,padding=31)
        a=fn.avg_pool1d(v.square(),75,60)
        z=torch.cat([a,a.mean(2,keepdims=True)],2).clamp_min(1e-6).log()
        return self.head(self.bn(z).flatten(1))

def local_view(w):
    sos=signal.butter(4,[3,48],fs=250,btype='bandpass',output='sos')
    x=signal.sosfiltfilt(sos,np.asarray(w,dtype='f8'),axis=-1)
    x-=x.mean(2,keepdims=True)
    x-=.68*x.mean(1,keepdims=True)
    v=np.mean(x*x,2,keepdims=True)
    med=np.median(v,1,keepdims=True)
    return np.ascontiguousarray(np.clip(x/np.sqrt(.25*v+.75*med+1e-9),-5,5),dtype='f4')

def fit_local(u,y):
    torch.manual_seed(7331)
    x=torch.as_tensor(u,device=D)
    y=torch.as_tensor(y,device=D,dtype=torch.long)
    model=Local().to(D)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    epochs=44
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00005)
    for e in range(epochs):
        model.train()
        for ix in torch.randperm(len(x),device=D).split(128):
            inp=x.index_select(0,ix)
            jitter=(1.+.055*torch.randn((len(ix),22,1),device=D))
            inp=inp*jitter
            loss=fn.cross_entropy(model(inp),y.index_select(0,ix),label_smoothing=.08)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        sched.step()
    model.eval();return model

@torch.inference_mode()
def logits(m,w):
    return torch.cat([m(u) for u in torch.as_tensor(w,device=D).split(128)]).cpu().numpy()
