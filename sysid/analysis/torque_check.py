import sys;sys.path.insert(0,__import__('os').path.dirname(__file__))
import numpy as np, ident
from scipy import signal as S
from scipy.optimize import least_squares
def get(p):
    D=ident.load(p);q,w=D['fb_pos'],D['fb_vel'];u=D['cmd_kp']*(D['cmd_pos']-q)+D['cmd_kd']*(D['cmd_vel']-w)+D['cmd_tau']
    a=S.savgol_filter(q,15,3,deriv=2,delta=.002);ws=S.savgol_filter(q,15,3,deriv=1,delta=.002);us=S.savgol_filter(u,15,3);fs=S.savgol_filter(D['fb_tau'],15,3)
    return D,u,us,fs,ws,a
r2=lambda y,e:1-np.var(e)/np.var(y)
print('regression y = J a + b w + Fc tanh(w/.05) + c')
for p in('T4_*A03*.csv','T4_*A06*.csv','T6F_*_noload_*.csv','T6S_*_noload_*.csv'):
    D,u,us,fs,w,a=get(p);A=np.stack([a,w,np.tanh(w/.05),np.ones_like(a)],1)
    for n,y in(('u',us),('fb',fs)):
        c=np.linalg.lstsq(A,y,rcond=None)[0];print(p,n,'J=%.5f b=%.4f Fc=%.4f c=%+.4f'%tuple(c),'R2 %.3f'%r2(y,y-A@c))
    # fb = g u - Ja a : is the gap (u - fb) inertial (a), viscous (w) or a lag of u?
    for nm,B in(('a',np.stack([a],1)),('w',np.stack([w],1)),('a,w',np.stack([a,w],1))):
        c=np.linalg.lstsq(B,us-fs,rcond=None)[0];print('   u-fb ~',nm,c.round(5),'R2 %.3f'%r2(us-fs,us-fs-B@c))
print('static ramps (T3B, shaft still): fb vs cmd')
D=ident.load('T3B_*.csv')
for s in dict.fromkeys(D['seg']):
    if s.startswith('ramp'):
        i=np.where((D['seg']==s))[0];i=i[abs(D['fb_pos'][i]-D['fb_pos'][i[0]])<.004]
        print(s,len(i),'slope %.2f'%np.polyfit(D['cmd_tau'][i],D['fb_tau'][i],1)[0] if len(i)>30 else '')
# current loop: v = kp(i*-i)+Ki int(i*-i); L i' = v - R i - Ke w ; torque = Kt i ; w measured
L,R,KK=.4065e-3,1.36,.665*.443
def cur(z,u,w,sub=20):
    kp,Ki,d=z;h=.002/sub;t=np.arange(len(u))*.002;T=u[0]*0;I=0.;o=np.empty(len(u));k0=0
    ud=np.interp(t-d,t,u)
    # implicit Euler on 2 states, per substep with held inputs
    M=np.linalg.inv(np.array([[1+h*(R+kp)/L,-h/L],[h*Ki,1.]]));x=np.zeros(2);P=np.linalg.matrix_power(M,sub)
    G=sum(np.linalg.matrix_power(M,j+1) for j in range(sub))
    for k in range(len(u)):
        o[k]=x[0];x=P@x+G@np.array([h*(kp*ud[k]-KK*w[k])/L,h*Ki*ud[k]])
    return o
Ds={p:get(p) for p in('T4_*A06*.csv','T4_*A03*.csv','T6S_*_noload_*.csv','T6F_*_noload_*.csv')}
D,u,us,fs,w,a=Ds['T4_*A06*.csv'];fb=D['fb_tau']
best=min((least_squares(lambda z:cur(z*[1,100,1e-3],u,w)-fb,z0,bounds=([0,.001,0],[50,1000,3]),diff_step=1e-3) for z0 in([.1,.5,.3],[1,5,.3],[.1,20,.3])),key=lambda r:r.cost)
z=best.x*[1,100,1e-3];print('current loop fit kp=%.3f V/A Ki=%.1f V/As d=%.2fms -> apparent inertia Kt Ke/Ki = %.5f'%(z[0],z[1],z[2]*1e3,KK/z[1]))
for p,(D,u,us,fs,w,a) in Ds.items():
    m=cur(z,u,w);print(p,'fb R2 %.3f  (u as fb: %.3f)'%(r2(D['fb_tau'],D['fb_tau']-m),r2(D['fb_tau'],D['fb_tau']-u)))
