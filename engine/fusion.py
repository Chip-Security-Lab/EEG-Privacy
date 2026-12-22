from core import *
import fuse114,origin114,diff117,layers118,fit119
def fit(d):
 fuse114.combine(d)
 p=work/'intermediate'/d
 p.mkdir(parents=True,exist_ok=True)
 np.save(p/'scores.npy',np.load(facts/f'{d}_pre.npz')['z'])
 origin114.one(d)
 diff117.save(d,diff117.prepare(d))
 layers118.rows(d)
 fit119.fit(d)
 fit119.apply(d)
 stamp(d,'16 branches calibrated')
if __name__=='__main__':fit(sys.argv[1])
