from early98 import *
def go(d,r):
    p=out98(d);f=p/f'ref{r}.ok'
    if f.exists():return
    ready(p/'scores.npy');ready(p/'base.ok')
    z,V=early(d,r)
    for j,y in enumerate(z):np.save(p/f'o{r}_{j}.npy',y)
    f.touch()
if __name__=='__main__':go(sys.argv[1],int(sys.argv[2]))
