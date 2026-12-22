"""Original numerical kernels. Loaded by engine/core.py with the native channel count."""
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

def fit(x_train, y_train, n):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    model = WholeEEG(n).to(device, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.0e-4)
    lossfn = nn.CrossEntropyLoss()
    y = torch.tensor(y_train, device=device, dtype=torch.long)
    model.train()
    for e in range(epochs):
        order = torch.randperm(len(y), device=device)
        for ix in order.split(batch):
            opt.zero_grad(set_to_none=True)
            pred = model(x_train.index_select(0, ix))
            loss = lossfn(pred, y[ix])
            loss.backward()
            opt.step()
        lr.step()
    model.eval()
    return model
