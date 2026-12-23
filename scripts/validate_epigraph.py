"""Independent multi-product audit using piecewise recourse-cost epigraphs.
No inventory-balance LP variables are used in this oracle.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np
from scipy.optimize import linprog
from supply_lab.core import Case, Scenarios, optimise, evaluate_plan, empirical_cvar


def tail(x, alpha):
    # Exact upper tail by sorted mass; independent of quantile-minimisation code.
    x=np.sort(np.asarray(x))[::-1]
    mass=(1-alpha)*len(x)
    whole=int(np.floor(mass))
    frac=mass-whole
    val=x[:whole].sum()
    if whole<len(x): val+=frac*x[whole]
    return float(val/mass)


def oracle(case, sc, lam, alpha):
    n,p=sc.demand.shape; s=len(case.suppliers)
    k=s*p; t0=k; eta=k+n*p; z0=eta+1
    nv=z0+n
    obj=np.zeros(nv);obj[:k]=case.cost.ravel();obj[t0:eta]=1/n
    obj[eta]=lam;obj[z0:]=lam/((1-alpha)*n)
    rows=[]; rhs=[]
    def row():return np.zeros(nv)
    for i in range(s):
        r=row();r[i*p:(i+1)*p]=1;rows.append(r);rhs.append(case.capacity[i])
    r=row();r[:k]=case.cost.ravel();rows.append(r);rhs.append(case.budget)
    for w in range(n):
      for j in range(p):
        d=sc.demand[w,j]-case.initial_stock[j]
        for slope,intercept in [(-case.holding_cost[j],0),
                                 (case.emergency_cost[j],0),
                                 (case.shortage_cost[j],-(case.shortage_cost[j]-case.emergency_cost[j])*case.emergency_capacity[j])]:
          # r[w,j] >= slope*(d - sum_i a_i*q_ij) + intercept
          r=row();r[t0+w*p+j]=-1
          r[np.arange(s)*p+j]=-slope*sc.availability[w]
          rows.append(r);rhs.append(-slope*d-intercept)
      r=row();r[:k]=case.cost.ravel();r[t0+w*p:t0+(w+1)*p]=1;r[eta]=-1;r[z0+w]=-1
      rows.append(r);rhs.append(0)
    bounds=[(0,None)]*nv;bounds[eta]=(None,None)
    opt=linprog(obj,A_ub=np.array(rows),b_ub=np.array(rhs),bounds=bounds,method='highs')
    assert opt.success,opt.message
    return opt.fun,opt.x[:k].reshape(s,p)


def main():
    rng=np.random.default_rng(88244992)
    report=[]
    for num in range(120):
      s=2+num%2;p=2+(num//2)%2;n=3+num%6
      emergency=rng.uniform(3,10,p);shortage=emergency+rng.uniform(1,20,p)
      case=Case(products=[f'p{j}' for j in range(p)],suppliers=[f's{i}' for i in range(s)],
        cost=rng.uniform(.5,8,(s,p)),capacity=rng.uniform(0,30,s),budget=float(rng.uniform(0,180)),
        initial_stock=rng.uniform(0,10,p),demand_mean=rng.uniform(3,25,p),demand_cv=np.zeros(p),
        demand_correlation=0,failure_probability=np.zeros(s),disrupted_fraction=np.zeros(s),
        regional_event_probability=0,regional_fraction=np.ones(s),emergency_capacity=rng.uniform(0,5,p),
        emergency_cost=emergency,shortage_cost=shortage,holding_cost=rng.uniform(.05,3,p))
      sc=Scenarios(rng.uniform(0,35,(n,p)),rng.choice([0,.2,.6,1],(n,s)))
      alpha=[0,.2,.5,.625,.95][num%5];lam=[0,.1,.5,2][num%4]
      observed=optimise(case,sc,lam,alpha)
      expected,q=oracle(case,sc,lam,alpha)
      np.testing.assert_allclose(observed.objective,expected,rtol=1e-8,atol=1e-6)
      # Independently calculate scenario loss with explicit supplier/product loops.
      losses=[]
      for w in range(n):
        loss=float(np.sum(observed.quantities*case.cost))
        for j in range(p):
          avail=case.initial_stock[j]+sum(sc.availability[w,i]*observed.quantities[i,j] for i in range(s))
          deficit=sc.demand[w,j]-avail
          loss+=max(-case.holding_cost[j]*deficit,case.emergency_cost[j]*deficit,
                    case.shortage_cost[j]*deficit-(case.shortage_cost[j]-case.emergency_cost[j])*case.emergency_capacity[j])
        losses.append(loss)
      np.testing.assert_allclose(observed.objective,np.mean(losses)+lam*tail(losses,alpha),rtol=1e-8,atol=1e-6)
      np.testing.assert_allclose(empirical_cvar(losses,alpha),tail(losses,alpha),rtol=1e-10,atol=1e-10)
      report.append({'instance':num,'suppliers':s,'products':p,'scenarios':n,'alpha':alpha,'lambda':lam,
                     'objective':observed.objective,'absolute_difference':float(abs(expected-observed.objective))})
    out=Path(__file__).resolve().parents[1] / 'results' / 'epigraph_audit.json'
    out.write_text(json.dumps(report,indent=2))
    print(json.dumps({'instances':len(report),'all_passed':True,'largest_abs_objective_difference':max(r['absolute_difference'] for r in report),'report':str(out)}))

if __name__=='__main__':main()
