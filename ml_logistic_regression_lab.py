"""Train logistic regression from scratch with gradient descent and evaluate accuracy."""
import math, random
def sigmoid(z): return 1/(1+math.exp(-max(-30,min(30,z))))
class LogisticRegression:
    def __init__(self,lr=0.1,epochs=500): self.lr,self.epochs,self.w,self.b=lr,epochs,[],0.0
    def fit(self,X,y):
        n,d=len(X),len(X[0]); self.mean=[sum(r[j] for r in X)/n for j in range(d)]
        self.std=[(sum((r[j]-self.mean[j])**2 for r in X)/n)**.5 or 1 for j in range(d)]
        Xs=[[(r[j]-self.mean[j])/self.std[j] for j in range(d)] for r in X]; self.w=[0.0]*d
        for _ in range(self.epochs):
            gw=[0.0]*d; gb=0.0
            for xi,yi in zip(Xs,y):
                e=sigmoid(sum(a*b for a,b in zip(self.w,xi))+self.b)-yi; gb+=e
                for j in range(d): gw[j]+=e*xi[j]
            for j in range(d): self.w[j]-=self.lr*gw[j]/n
            self.b-=self.lr*gb/n
        return self
    def predict_proba(self,x):
        xs=[(x[j]-self.mean[j])/self.std[j] for j in range(len(x))]
        return sigmoid(sum(a*b for a,b in zip(self.w,xs))+self.b)
    def predict(self,x): return int(self.predict_proba(x)>=0.5)
def main():
    random.seed(7); X=[]; y=[]
    for i in range(120):
        c=i%2; X.append([random.gauss(2*c,0.7),random.gauss(3*c,0.8)]); y.append(c)
    m=LogisticRegression().fit(X,y); pred=[m.predict(x) for x in X]
    acc=sum(p==t for p,t in zip(pred,y))/len(y)
    loss=-sum(t*math.log(max(m.predict_proba(x),1e-9))+(1-t)*math.log(max(1-m.predict_proba(x),1e-9)) for x,t in zip(X,y))/len(y)
    print(f"Weights={[round(w,3) for w in m.w]} bias={m.b:.3f}")
    print(f"Train accuracy={acc:.1%} log-loss={loss:.3f}")
    for s in ([0,0],[2,3],[1,1.5]): print(s,"P(class1)=",round(m.predict_proba(s),3),"->",m.predict(s))
if __name__=="__main__": main()
