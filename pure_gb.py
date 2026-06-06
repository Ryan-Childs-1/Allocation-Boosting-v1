from __future__ import annotations
from dataclasses import dataclass
import json, pickle, gzip
from pathlib import Path
import numpy as np

@dataclass
class TinyTree:
    feature: int
    threshold: float
    left_value: float = 0.0
    right_value: float = 0.0
    left_feature: int | None = None
    left_threshold: float | None = None
    left_left_value: float | None = None
    left_right_value: float | None = None
    right_feature: int | None = None
    right_threshold: float | None = None
    right_left_value: float | None = None
    right_right_value: float | None = None

    def predict(self, X):
        root = X[:, self.feature] <= self.threshold
        out = np.empty(X.shape[0], dtype=np.float32)
        if self.left_feature is None:
            out[root] = self.left_value
        else:
            m = root
            sub = X[m, self.left_feature] <= self.left_threshold
            vals = np.where(sub, self.left_left_value, self.left_right_value)
            out[m] = vals
        if self.right_feature is None:
            out[~root] = self.right_value
        else:
            m = ~root
            sub = X[m, self.right_feature] <= self.right_threshold
            vals = np.where(sub, self.right_left_value, self.right_right_value)
            out[m] = vals
        return out

    def to_dict(self): return self.__dict__.copy()
    @classmethod
    def from_dict(cls,d): return cls(**d)


def _leaf_value(y):
    return float(np.mean(y)) if len(y) else 0.0


def _best_stump(X, y, feature_idx, min_leaf=25, max_bins=32):
    n=len(y); best=None; best_sse=np.inf
    if n < min_leaf*2: return None
    for j in feature_idx:
        x=X[:,j]
        qs=np.linspace(5,95,max_bins)
        ths=np.unique(np.nanpercentile(x,qs))
        for th in ths:
            m=x<=th
            nl=int(m.sum()); nr=n-nl
            if nl<min_leaf or nr<min_leaf: continue
            lv=float(y[m].mean()); rv=float(y[~m].mean())
            sse=float(((y[m]-lv)**2).sum()+((y[~m]-rv)**2).sum())
            if sse<best_sse:
                best_sse=sse; best=(int(j),float(th),lv,rv,m)
    return best


def fit_tiny_tree(X, y, rng, max_features=28, min_leaf=30, max_bins=24, depth=2):
    p=X.shape[1]
    feat=rng.choice(p, size=min(p,max_features), replace=False)
    root=_best_stump(X,y,feat,min_leaf,max_bins)
    if root is None:
        return TinyTree(0,0.0,_leaf_value(y),_leaf_value(y))
    j,th,lv,rv,mask=root
    tree=TinyTree(j,th,lv,rv)
    if depth>=2:
        # optional child stumps
        if mask.sum() >= min_leaf*2:
            child=_best_stump(X[mask],y[mask],feat,min_leaf,max_bins//2)
            if child is not None:
                cj,ct,cl,cr,_=child
                tree.left_feature=cj; tree.left_threshold=ct; tree.left_left_value=cl; tree.left_right_value=cr
        if (~mask).sum() >= min_leaf*2:
            child=_best_stump(X[~mask],y[~mask],feat,min_leaf,max_bins//2)
            if child is not None:
                cj,ct,cl,cr,_=child
                tree.right_feature=cj; tree.right_threshold=ct; tree.right_left_value=cl; tree.right_right_value=cr
    return tree

class PureGBRegressor:
    def __init__(self, n_estimators=120, learning_rate=0.045, max_features=30, min_leaf=35, max_bins=24, depth=2, random_state=42):
        self.n_estimators=n_estimators; self.learning_rate=learning_rate; self.max_features=max_features; self.min_leaf=min_leaf; self.max_bins=max_bins; self.depth=depth; self.random_state=random_state
        self.base_=0.0; self.trees=[]
    def fit(self,X,y, sample_weight=None, verbose=False):
        X=np.asarray(X,np.float32); y=np.asarray(y,np.float32)
        self.base_=float(np.average(y, weights=sample_weight) if sample_weight is not None else y.mean()) if len(y) else 0.0
        pred=np.full(len(y), self.base_, dtype=np.float32)
        rng=np.random.default_rng(self.random_state)
        self.trees=[]
        for i in range(self.n_estimators):
            residual=y-pred
            if sample_weight is not None: residual=residual*np.asarray(sample_weight,dtype=np.float32)
            tree=fit_tiny_tree(X,residual,rng,self.max_features,self.min_leaf,self.max_bins,self.depth)
            update=tree.predict(X)
            pred += self.learning_rate*update
            self.trees.append(tree)
            if verbose and (i+1)%20==0:
                mae=float(np.mean(np.abs(y-pred))); print(f'  reg tree {i+1}/{self.n_estimators} mae={mae:.4f}', flush=True)
        return self
    def predict(self,X):
        X=np.asarray(X,np.float32); pred=np.full(X.shape[0], self.base_, dtype=np.float32)
        for t in self.trees: pred += self.learning_rate*t.predict(X)
        return pred
    def to_dict(self):
        return {'kind':'regressor','params':{k:getattr(self,k) for k in ['n_estimators','learning_rate','max_features','min_leaf','max_bins','depth','random_state']},'base':self.base_,'trees':[t.to_dict() for t in self.trees]}
    @classmethod
    def from_dict(cls,d):
        m=cls(**d.get('params',{})); m.base_=d.get('base',0.0); m.trees=[TinyTree.from_dict(x) for x in d.get('trees',[])]; return m

class PureGBClassifier(PureGBRegressor):
    def fit(self,X,y, sample_weight=None, verbose=False):
        X=np.asarray(X,np.float32); y=np.asarray(y,np.float32)
        pos=float(np.clip(np.mean(y),1e-4,1-1e-4)); self.base_=float(np.log(pos/(1-pos)))
        raw=np.full(len(y), self.base_, dtype=np.float32)
        rng=np.random.default_rng(self.random_state)
        self.trees=[]
        for i in range(self.n_estimators):
            p=1/(1+np.exp(-np.clip(raw,-30,30)))
            residual=y-p
            if sample_weight is not None: residual=residual*np.asarray(sample_weight,dtype=np.float32)
            tree=fit_tiny_tree(X,residual,rng,self.max_features,self.min_leaf,self.max_bins,self.depth)
            update=tree.predict(X)
            raw += self.learning_rate*update
            self.trees.append(tree)
            if verbose and (i+1)%20==0:
                pred=(1/(1+np.exp(-np.clip(raw,-30,30)))>=0.5).astype(int)
                acc=float((pred==y).mean()); print(f'  clf tree {i+1}/{self.n_estimators} acc={acc:.4f}', flush=True)
        return self
    def predict_proba(self,X):
        raw=super().predict(X)
        p=1/(1+np.exp(-np.clip(raw,-30,30)))
        return np.vstack([1-p,p]).T
    def predict(self,X): return (self.predict_proba(X)[:,1]>=0.5).astype(int)
    def to_dict(self):
        d=super().to_dict(); d['kind']='classifier'; return d
    @classmethod
    def from_dict(cls,d):
        m=cls(**d.get('params',{})); m.base_=d.get('base',0.0); m.trees=[TinyTree.from_dict(x) for x in d.get('trees',[])]; return m

def model_from_dict(d):
    return PureGBClassifier.from_dict(d) if d.get('kind')=='classifier' else PureGBRegressor.from_dict(d)

class AllocationGBBundle:
    def __init__(self, models: dict, feature_stats: dict, metadata: dict):
        self.models=models; self.feature_stats=feature_stats; self.metadata=metadata
    def to_dict(self): return {'models':{k:v.to_dict() for k,v in self.models.items()},'feature_stats':self.feature_stats,'metadata':self.metadata}
    @classmethod
    def from_dict(cls,d): return cls({k:model_from_dict(v) for k,v in d['models'].items()}, d['feature_stats'], d.get('metadata',{}))
    def save(self,path):
        path=Path(path)
        data=pickle.dumps(self.to_dict(), protocol=pickle.HIGHEST_PROTOCOL)
        if path.suffix.endswith('.gz'):
            path.write_bytes(gzip.compress(data, compresslevel=9))
        else:
            path.write_bytes(data)
    @classmethod
    def load(cls,path):
        data=Path(path).read_bytes()
        try: obj=pickle.loads(gzip.decompress(data))
        except Exception: obj=pickle.loads(data)
        return cls.from_dict(obj)
