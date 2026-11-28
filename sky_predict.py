"""sky_predict.py - 실제 별의 관측값에서 앞으로의 천구 위치를 예측한다.

사용:  python sky_predict.py stars.csv -o predictions.csv --times 0 0.1 1 --mc 500
필요:  numpy, scipy
은하 모델 정의는 galaxy_orbits.ipynb 에서 그대로 가져왔다. 모델을 바꾸면 양쪽을 맞춰야 한다.
시간 t 는 관측 기준 시각(Gaia DR3 는 J2016.0)부터의 Myr 이며 0 이상만 지원한다.
넣지 않은 것: 개별 별/분자운의 중력, 동반성에 의한 궤도 운동, 빛의 이동 시간, 시차 영점 보정, 측정 오차 사이의 상관.
"""
import argparse, csv
import numpy as np
from scipy.special import gammainc, gamma, erf
from scipy.integrate import cumulative_trapezoid

T_UNIT  = 977.792         # Myr per [kpc/(km/s)]

G       = 4.30091e-6      # kpc (km/s)^2 / Msun

K_MASYR = 4.740470446     # (mas/yr)*kpc -> km/s

SENSE   = -1              # 은하 회전: phi 감소 방향 (NGP에서 시계방향)

R0, Z_SUN = 8.178, 0.0208          # GRAVITY 2019, Bennett & Bovy 2019

V0        = 233.0                  # 원형속도 (McMillan 2017 근처)

U_SUN, V_SUN, W_SUN = 11.1, 12.24, 7.25   # LSR 대비 태양 운동 (Schonrich+2010)

T_END, DT = 500.0, 1.0     # Myr

class AxisymMW:
    # 팽대부(멱법칙+컷오프) + Miyamoto-Nagai 원반 + NFW 할로. 힘은 해석적.
    def __init__(self, R0=R0, v0=V0, f_bulge=0.05, f_disk=0.60, f_halo=0.35,
                 alpha=1.8, rc=1.9, a_d=3.0, b_d=0.28, a_h=16.0):
        self.R0, self.v0 = R0, v0
        # 팽대부: rho ~ r^-alpha exp(-(r/rc)^2),  M(<r) ~ gammainc
        self.alpha, self.rc, self.s = alpha, rc, (3 - alpha)/2
        self._P = lambda r: gammainc(self.s, (r/rc)**2) * gamma(self.s)
        self.A_b = f_bulge * v0**2 * R0 / self._P(R0)
        # 원반
        self.a_d, self.b_d = a_d, b_d
        self.GM_d = f_disk * v0**2 * (R0**2 + (a_d + b_d)**2)**1.5 / R0**2
        # 할로
        self.a_h = a_h
        self._m = lambda x: np.log1p(x) - x/(1 + x)
        self.GM_h = f_halo * v0**2 * R0 / self._m(R0/a_h)
        # 팽대부 퍼텐셜 테이블 (에너지 검사용)
        rg = np.logspace(-4, 3.5, 6000)
        ab = self.A_b * self._P(rg)/rg**2
        integ = cumulative_trapezoid(ab, rg, initial=0)
        self._rg = rg
        self._phi_b = -(integ[-1] - integ) - self.A_b*gamma(self.s)/rg[-1]

    # ---- 힘 ----
    def disk_forces(self, R, z):                    # (F_R, F_z)
        B = np.sqrt(z*z + self.b_d**2)
        D3 = (R*R + (self.a_d + B)**2)**1.5
        return -self.GM_d*R/D3, -self.GM_d*z*(self.a_d + B)/(B*D3)

    def sph_forces(self, x, y, z):                  # 팽대부 + 할로
        r = np.sqrt(x*x + y*y + z*z) + 1e-9
        a = -(self.A_b*self._P(r)/r**2 + self.GM_h*self._m(r/self.a_h)/r**2)
        f = a/r
        return f*x, f*y, f*z

    def acc(self, pos, t=0.0):
        x, y, z = pos.T
        R = np.hypot(x, y) + 1e-12
        FR, Fz = self.disk_forces(R, z)
        ax, ay, az = self.sph_forces(x, y, z)
        return np.column_stack([ax + FR*x/R, ay + FR*y/R, az + Fz])

    # ---- 퍼텐셜 (검증용) ----
    def potential(self, pos):
        x, y, z = pos.T
        R = np.hypot(x, y); r = np.sqrt(R*R + z*z) + 1e-9
        B = np.sqrt(z*z + self.b_d**2)
        phi_d = -self.GM_d/np.sqrt(R*R + (self.a_d + B)**2)
        phi_h = -self.GM_h*np.log1p(r/self.a_h)/r
        phi_b = np.interp(r, self._rg, self._phi_b)
        return phi_d + phi_h + phi_b

    def halo_density(self, r):                      # NFW, 역학적 마찰에 사용
        rho_s = self.GM_h/G/(4*np.pi*self.a_h**3)
        x = r/self.a_h
        return rho_s/(x*(1 + x)**2)

    # ---- 회전곡선 / 에피사이클 진동수 ----
    def vcirc(self, R):
        R = np.atleast_1d(np.asarray(R, float))
        pos = np.column_stack([R, 0*R, 0*R])
        return np.sqrt(-R*self.acc(pos)[:, 0])

    def omega_kappa(self, R, h=1e-3):
        R = np.atleast_1d(np.asarray(R, float))
        Om2 = lambda r: (self.vcirc(r)/r)**2
        dOm2 = (Om2(R + h) - Om2(R - h))/(2*h)
        Om = self.vcirc(R)/R
        return Om, np.sqrt(R*dOm2 + 4*Om**2)

MW = AxisymMW()

class Galaxy:
    # 축대칭 배경 + 선택적 섭동. 각 섭동은 acc(pos, t) 를 가진 객체 (t 는 Myr)
    def __init__(self, base, bar=None, spiral=None, warp=None, lmc=None):
        self.base, self.bar, self.spiral, self.warp, self.lmc = base, bar, spiral, warp, lmc

    def acc(self, pos, t=0.0):
        if self.warp is None:
            a = self.base.acc(pos, t)
        else:                                        # 워프: 원반 퍼텐셜을 Phi_d(R, z - z_w) 로 교체
            x, y, z = pos.T
            R = np.hypot(x, y) + 1e-12; phi = np.arctan2(y, x)
            zw, dzR, dzphi = self.warp.surface(R, phi, t)
            FR, Fz = self.base.disk_forces(R, z - zw)
            aR = FR - Fz*dzR                         # 연쇄법칙으로 나오는 보정항
            aphi = -Fz*dzphi/R
            sx, sy, sz = self.base.sph_forces(x, y, z)
            c, s = x/R, y/R
            a = np.column_stack([aR*c - aphi*s + sx, aR*s + aphi*c + sy, Fz + sz])
        for comp in (self.bar, self.spiral, self.lmc):
            if comp is not None:
                a = a + comp.acc(pos, t)
        return a

SUN_POS = np.array([-R0, 0.0, Z_SUN]); SUN_VEL = np.array([U_SUN, V0 + V_SUN, W_SUN])

SUN_POS = np.array([-R0, 0.0, Z_SUN]); SUN_VEL = np.array([U_SUN, V0 + V_SUN, W_SUN])

def growth(t, t1, t2):
    # Dehnen(2000) 부드러운 증가함수: t<=t1 에서 0, t>=t2 에서 1
    if t <= t1: return 0.0
    if t >= t2: return 1.0
    xi = 2*(t - t1)/(t2 - t1) - 1
    return 3/16*xi**5 - 5/8*xi**3 + 15/16*xi + 0.5

class DehnenBar:
    def __init__(self, alpha=0.01, Rb=4.5, Omega=39.0, angle_deg=27.0, t_grow=(0.0, 200.0), v0=V0, R0=R0):
        self.A = alpha*v0**2*(R0/Rb)**3/3.0
        self.Rb, self.Omega, self.t_grow = Rb, Omega, t_grow
        # 태양(x=-R0)에서 본 근접 쪽 장축이 l>0 (y>0) 이 되도록: 장축 방위각 = 180 - angle (mod 180)
        self.phi0 = np.radians(180.0 - angle_deg)

    def angle(self, t):
        return self.phi0 + SENSE*self.Omega*t/T_UNIT

    def acc(self, pos, t):
        g_t = growth(t, *self.t_grow)
        if g_t == 0.0: return 0.0
        ang = self.angle(t); c, s = np.cos(ang), np.sin(ang)
        x, y, z = pos.T
        xp, yp = c*x + s*y, -s*x + c*y                 # 막대 좌표계 (x' = 장축)
        r2 = xp*xp + yp*yp + z*z + 1e-12; r = np.sqrt(r2)
        inner = r < self.Rb
        g  = np.where(inner, (r/self.Rb)**3 - 2, -(self.Rb/r)**3)
        gp = np.where(inner, 3*r**2/self.Rb**3, 3*self.Rb**3/r**4)
        h, hp = g/r2, gp/r2 - 2*g/r**3
        Q = xp*xp - yp*yp
        A = self.A*g_t                                  # Phi = A Q h(r)
        dx, dy, dz = A*(2*xp*h + Q*hp*xp/r), A*(-2*yp*h + Q*hp*yp/r), A*Q*hp*z/r
        return -np.column_stack([c*dx - s*dy, s*dx + c*dy, dz])

class LogSpiral:
    def __init__(self, m=2, pitch_deg=12.5, Omega=22.0, f_R=0.05, crest_deg=225.0, R_ref=R0,
                 R_s=8.0, R_in=3.0, w_in=0.5, h_z=0.5, t_grow=(0.0, 200.0), v0=V0):
        self.m, self.tan_i, self.Omega = m, np.tan(np.radians(pitch_deg)), Omega
        self.phi0, self.R_ref, self.R_s, self.R_in, self.w_in, self.h_z = np.radians(crest_deg), R_ref, R_s, R_in, w_in, h_z
        self.A0 = f_R*v0**2*self.tan_i/m
        self.t_grow = t_grow

    def amp(self, R):
        S = 1/(1 + np.exp(-(R - self.R_in)/self.w_in))
        E = np.exp(-(R - self.R_ref)/self.R_s)
        A = self.A0*E*S
        return A, -A/self.R_s + self.A0*E*S*(1 - S)/self.w_in

    def crest_phi(self, R, t, k=0):               # 퍼텐셜 마루 위치 (그리기용)
        return self.phi0 + SENSE*self.Omega*t/T_UNIT + np.log(R/self.R_ref)/self.tan_i + k*np.pi

    def acc(self, pos, t):
        g_t = growth(t, *self.t_grow)
        if g_t == 0.0: return 0.0
        x, y, z = pos.T
        R = np.hypot(x, y) + 1e-9; phi = np.arctan2(y, x)
        phi_p = self.phi0 + SENSE*self.Omega*t/T_UNIT
        gam = self.m*(phi - phi_p) - self.m*np.log(R/self.R_ref)/self.tan_i
        A, dA = self.amp(R); Dz = np.exp(-0.5*(z/self.h_z)**2)
        cg, sg = np.cos(gam), np.sin(gam)
        dPdR   = (-dA*cg + A*sg*(-self.m/(R*self.tan_i)))*Dz
        dPdphi = A*sg*self.m*Dz
        dPdz   = A*cg*Dz*z/self.h_z**2
        aR, aphi = -dPdR*g_t, -dPdphi/R*g_t
        c, s = x/R, y/R
        return np.column_stack([aR*c - aphi*s, aR*s + aphi*c, -dPdz*g_t])

class Warp:
    def __init__(self, A=0.6, R_w=8.0, R_ref=15.0, Omega=10.0, lon0_deg=0.0):
        self.A, self.R_w, self.R_ref, self.Omega, self.phi0 = A, R_w, R_ref, Omega, np.radians(lon0_deg)

    def phi_n(self, t):
        return self.phi0 + SENSE*self.Omega*t/T_UNIT          # line of nodes (회전 방향으로 세차)

    def surface(self, R, phi, t):
        w = self.R_ref - self.R_w
        s = np.clip(R - self.R_w, 0, None)/w
        h, dh = self.A*s**2, 2*self.A*s/w
        a = phi - self.phi_n(t)
        return h*np.sin(a), dh*np.sin(a), h*np.cos(a)         # z_w, dz_w/dR, dz_w/dphi

    def apply_ic(self, pos, vel, t=0.0):
        x, y = pos[:, 0], pos[:, 1]
        R = np.hypot(x, y); phi = np.arctan2(y, x)
        zw, _, dzphi = self.surface(R, phi, t)
        phidot = (x*vel[:, 1] - y*vel[:, 0])/R**2             # [km/s/kpc]
        pos[:, 2] += zw
        vel[:, 2] += (phidot - SENSE*self.Omega)*dzphi

class LMCPerturber:
    def __init__(self, MW, x0, v0, M=1.5e11, eps=10.0, t_end=T_END, dt=DT, df=True, lnL=1.5):
        self.MW, self.M, self.eps, self.df, self.lnL, self.dt = MW, M, eps, df, lnL, dt
        n = int(round(t_end/dt)); dtT = dt/T_UNIT
        X = np.zeros((n + 1, 3)); V = np.zeros((n + 1, 3)); X[0], V[0] = x0, v0
        f = lambda x, v: (v, self.accel(x, v))
        for i in range(n):                                   # RK4
            k1 = f(X[i], V[i])
            k2 = f(X[i] + 0.5*dtT*k1[0], V[i] + 0.5*dtT*k1[1])
            k3 = f(X[i] + 0.5*dtT*k2[0], V[i] + 0.5*dtT*k2[1])
            k4 = f(X[i] + dtT*k3[0], V[i] + dtT*k3[1])
            X[i+1] = X[i] + dtT/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            V[i+1] = V[i] + dtT/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        self.t, self.X, self.V = np.arange(n + 1)*dt, X, V

    def accel(self, x, v):                                    # LMC 의 가속도 (은하 중심 좌표계)
        a = self.MW.acc(x[None, :])[0] - G*self.M*x/(x@x + self.eps**2)**1.5   # 은하 인력 + 은하 중심의 반사 가속
        if self.df:
            r, vm = np.linalg.norm(x), np.linalg.norm(v)
            sig = np.sqrt(0.5*r*np.linalg.norm(self.MW.acc(x[None, :])[0]))
            Xn = vm/(np.sqrt(2)*sig); F = erf(Xn) - 2*Xn/np.sqrt(np.pi)*np.exp(-Xn**2)
            a = a - 4*np.pi*G**2*self.M*self.MW.halo_density(r)*self.lnL*F*v/vm**3
        return a

    def xL(self, t):
        i = min(max(t/self.dt, 0), len(self.X) - 1.000001); k = int(i); f = i - k
        return (1 - f)*self.X[k] + f*self.X[k + 1]

    def acc(self, pos, t):                                    # 별이 받는 LMC 힘 (직접 + 간접)
        xl = self.xL(t); d = pos - xl
        r2 = (d*d).sum(1) + self.eps**2
        return -G*self.M*d/r2[:, None]**1.5 - G*self.M*xl/(xl@xl + self.eps**2)**1.5

LMC_X0, LMC_V0 = np.array([-1.0, -41.0, -28.0]), np.array([-57.0, -226.0, 221.0])

A_G = np.array([[-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
                [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
                [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669]])

def to_sky(pos_star, vel_star, pos_sun, vel_sun):
    r = pos_star - pos_sun; v = vel_star - vel_sun
    d = np.linalg.norm(r, axis=1)
    l = np.arctan2(r[:, 1], r[:, 0]) % (2*np.pi); b = np.arcsin(r[:, 2]/d)
    n = r/d[:, None]
    e_l = np.column_stack([-np.sin(l), np.cos(l), 0*l])
    e_b = np.column_stack([-np.sin(b)*np.cos(l), -np.sin(b)*np.sin(l), np.cos(b)])
    out = dict(d=d, l=l, b=b, vr=(v*n).sum(1), mu_l=(v*e_l).sum(1)/(K_MASYR*d), mu_b=(v*e_b).sum(1)/(K_MASYR*d))
    ri, vi = r @ A_G, v @ A_G                        # r_icrs = A_G^T r_gal  (행벡터 표기)
    al = np.arctan2(ri[:, 1], ri[:, 0]) % (2*np.pi); de = np.arcsin(ri[:, 2]/d)
    e_a = np.column_stack([-np.sin(al), np.cos(al), 0*al])
    e_d = np.column_stack([-np.sin(de)*np.cos(al), -np.sin(de)*np.sin(al), np.cos(de)])
    out.update(ra=al, dec=de, mu_a=(vi*e_a).sum(1)/(K_MASYR*d), mu_d=(vi*e_d).sum(1)/(K_MASYR*d))
    return out

# ======================================================================
# 실제 별의 천구 위치 예측
# ======================================================================
DEG = np.pi/180

def from_sky(ra, dec, parallax, pmra, pmdec, rv):
    """ICRS 관측값 -> 은하 좌표계 위치[kpc], 속도[km/s]. ra, dec [deg], parallax [mas], pm [mas/yr] (pmra = mu_alpha*), rv [km/s]"""
    ra, dec, plx, pmra, pmdec, rv = [np.atleast_1d(np.asarray(a, float)) for a in (ra, dec, parallax, pmra, pmdec, rv)]
    if np.any(plx <= 0):
        raise ValueError('시차는 0보다 커야 한다')
    a, d, dist = ra*DEG, dec*DEG, 1.0/plx                       # kpc
    n = np.column_stack([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)])
    e_a = np.column_stack([-np.sin(a), np.cos(a), 0*a])
    e_d = np.column_stack([-np.sin(d)*np.cos(a), -np.sin(d)*np.sin(a), np.cos(d)])
    r = n*dist[:, None]
    v = n*rv[:, None] + K_MASYR*dist[:, None]*(pmra[:, None]*e_a + pmdec[:, None]*e_d)
    return SUN_POS + r @ A_G.T, SUN_VEL + v @ A_G.T             # r_gal = A_G r_icrs

def present_galaxy(t_end, bar_speed=39.0, bar=True, spiral=True, warp=True, lmc=True):
    """현재(t=0)에 이미 섭동이 다 켜져 있는 은하. 노트북 §3 의 '서서히 켜기'는 쓰지 않는다."""
    on = (-2.0, -1.0)
    return Galaxy(MW,
        bar=DehnenBar(Omega=bar_speed, Rb=3.4 if bar_speed > 45 else 4.5, t_grow=on) if bar else None,
        spiral=LogSpiral(t_grow=on) if spiral else None,
        warp=Warp() if warp else None,
        lmc=LMCPerturber(MW, LMC_X0, LMC_V0, t_end=float(np.ceil(t_end)) + 1.0, dt=1.0) if lmc else None)

def integrate_to(gal, pos, vel, times, max_step=0.05):
    """float64 leapfrog. times [Myr] 는 0 이상 오름차순. 반환: 위치, 속도 (len(times), N, 3)"""
    times = np.asarray(times, float)
    if times[0] < 0 or np.any(np.diff(times) < 0):
        raise ValueError('times 는 0 이상의 오름차순이어야 한다 (과거 방향은 LMC 궤도가 없어 지원하지 않음)')
    x, v, t = np.array(pos, float), np.array(vel, float), 0.0
    a = gal.acc(x, 0.0); X, V = [], []
    for target in times:
        n = int(np.ceil((target - t)/max_step - 1e-9))
        if n > 0:
            h = (target - t)/n; hT = h/T_UNIT
            for k in range(n):
                v += 0.5*hT*a; x += hT*v; a = gal.acc(x, t + (k + 1)*h); v += 0.5*hT*a
            t = target
        X.append(x.copy()); V.append(v.copy())
    return np.array(X), np.array(V)

def sky_track(gal, ra, dec, parallax, pmra, pmdec, rv, times, max_step=0.05):
    """별들의 시각별 천구 좌표. 반환 dict, 각 항목 모양 (len(times), N). 각도는 deg, d 는 pc"""
    p, v = from_sky(ra, dec, parallax, pmra, pmdec, rv)
    X, V = integrate_to(gal, np.vstack([SUN_POS, p]), np.vstack([SUN_VEL, v]), times, max_step)   # 0번 = 태양
    return _pack([to_sky(X[k][1:], V[k][1:], X[k][0], V[k][0]) for k in range(len(X))])

def _pack(list_):
    out = {k: np.array([s[k] for s in list_]) for k in list_[0]}
    for k in ('ra', 'dec', 'l', 'b'):
        out[k] = np.degrees(out[k])
    out['d'] = out['d']*1000.0                                   # pc
    return out

def straight_line(ra, dec, parallax, pmra, pmdec, rv, times):
    """중력을 무시한 3D 등속 직선 운동 (태양 기준). 원근 효과는 포함된다."""
    p, v = from_sky(ra, dec, parallax, pmra, pmdec, rv)
    r, u = p - SUN_POS, v - SUN_VEL
    return _pack([to_sky(r + u*(t/T_UNIT), u, np.zeros(3), np.zeros(3)) for t in times])

def linear_pm(ra, dec, pmra, pmdec, times):
    """가장 단순한 외삽: 지금의 고유운동으로 대원을 따라 등속 이동. 반환 ra, dec [deg]"""
    a, d = np.atleast_1d(ra)*DEG, np.atleast_1d(dec)*DEG
    mua, mud = np.atleast_1d(pmra), np.atleast_1d(pmdec); mu = np.hypot(mua, mud)
    n = np.column_stack([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)])
    e = (mua[:, None]*np.column_stack([-np.sin(a), np.cos(a), 0*a]) +
         mud[:, None]*np.column_stack([-np.sin(d)*np.cos(a), -np.sin(d)*np.sin(a), np.cos(d)]))/np.maximum(mu, 1e-12)[:, None]
    RA, DEC = [], []
    for t in times:
        th = (mu*t*1e6/3.6e6)*DEG
        m = n*np.cos(th)[:, None] + e*np.sin(th)[:, None]
        RA.append(np.degrees(np.arctan2(m[:, 1], m[:, 0])) % 360); DEC.append(np.degrees(np.arcsin(np.clip(m[:, 2], -1, 1))))
    return np.array(RA), np.array(DEC)

def separation(ra1, dec1, ra2, dec2):
    """두 하늘 위치 사이 각거리 [deg]"""
    a1, d1, a2, d2 = [np.asarray(x)*DEG for x in (ra1, dec1, ra2, dec2)]
    h = np.sin((d2 - d1)/2)**2 + np.cos(d1)*np.cos(d2)*np.sin((a2 - a1)/2)**2
    return np.degrees(2*np.arcsin(np.sqrt(np.clip(h, 0, 1))))

# ---------------- 별 목록(CSV) 처리 ----------------
FIELDS = ['ra_deg', 'dec_deg', 'parallax_mas', 'pmra_masyr', 'pmdec_masyr', 'rv_kms']
ERRS = ['parallax_err', 'pmra_err', 'pmdec_err', 'rv_err']

def read_catalog(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    for row in rows:
        missing = [f for f in FIELDS if not (row.get(f) or '').strip()]
        if missing:
            raise ValueError(f"{row.get('name')}: 필수 값이 비어 있음 {missing}")
        for f in FIELDS:
            row[f] = float(row[f])
        row['missing_err'] = [e for e in ERRS if not (row.get(e) or '').strip()]
        for e in ERRS:
            row[e] = float(row[e]) if (row.get(e) or '').strip() else 0.0
    return rows

def monte_carlo(gal, star, times, n=500, seed=1, max_step=0.05):
    """측정 오차를 독립 가우시안으로 흔든다 (항목 간 상관은 무시). 비어 있는 오차는 0."""
    rng = np.random.default_rng(seed)
    g = lambda f, e: star[f] + star[e]*rng.standard_normal(n)
    o = np.ones(n)
    return sky_track(gal, star['ra_deg']*o, star['dec_deg']*o, g('parallax_mas', 'parallax_err'),
                     g('pmra_masyr', 'pmra_err'), g('pmdec_masyr', 'pmdec_err'), g('rv_kms', 'rv_err'), times, max_step)

def predict(catalog, times, gal=None, n_mc=500, max_step=0.05):
    """별마다 시각별 예측(중심값)과 측정 오차에 의한 하늘 위치 68/95% 반경[deg]을 돌려준다."""
    times = np.asarray(times, float)
    gal = gal or present_galaxy(times[-1])
    c = sky_track(gal, *[[s[f] for s in catalog] for f in FIELDS], times, max_step)
    out = []
    for i, s in enumerate(catalog):
        m = monte_carlo(gal, s, times, n=n_mc, max_step=max_step) if n_mc else None
        for k, t in enumerate(times):
            row = dict(name=s['name'], t_myr=float(t), ra_deg=c['ra'][k, i], dec_deg=c['dec'][k, i], l_deg=c['l'][k, i], b_deg=c['b'][k, i],
                       dist_pc=c['d'][k, i], pmra_masyr=c['mu_a'][k, i], pmdec_masyr=c['mu_d'][k, i], rv_kms=c['vr'][k, i])
            if m is not None:
                sep = separation(m['ra'][k], m['dec'][k], c['ra'][k, i], c['dec'][k, i])
                lo, hi = np.percentile(m['d'][k], [5, 95])
                row.update(sky_r68_deg=np.percentile(sep, 68), sky_r95_deg=np.percentile(sep, 95), dist_p05_pc=lo, dist_p95_pc=hi)
            row['missing_errors'] = ' '.join(s['missing_err'])
            out.append(row)
    return out

def closest_approach(gal, star, t_max=3.0, n_mc=1000, seed=1):
    """t_max [Myr] 안에서 태양에 가장 가까워지는 시각[Myr]과 거리[pc] (중심값, MC 표본)"""
    def run(n):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((4, n)) if n > 1 else np.zeros((4, 1))
        vals = [star[f] + star[e]*z[j] for j, (f, e) in enumerate(zip(FIELDS[2:], ERRS))]
        o = np.ones(max(n, 1))
        p, v = from_sky(star['ra_deg']*o, star['dec_deg']*o, *vals)
        times = np.arange(0.0, t_max + 1e-9, 0.01)
        X, V = integrate_to(gal, np.vstack([SUN_POS, p]), np.vstack([SUN_VEL, v]), times, max_step=0.01)
        r = X[:, 1:] - X[:, :1]; u = V[:, 1:] - V[:, :1]
        k = np.argmin((r**2).sum(2), axis=0); i = np.arange(r.shape[1])
        r0, u0 = r[k, i], u[k, i]                                # 최근접 표본 주변은 직선으로 보정
        tau = -(r0*u0).sum(1)/(u0**2).sum(1)
        return times[k] + tau*T_UNIT, 1000*np.linalg.norm(r0 + u0*tau[:, None], axis=1)
    return run(1), run(n_mc)

def main(argv=None):
    ap = argparse.ArgumentParser(description='별 목록의 천구 위치 변화 예측')
    ap.add_argument('catalog'); ap.add_argument('-o', '--out', default='predictions.csv')
    ap.add_argument('--times', type=float, nargs='+', default=[0, 0.01, 0.05, 0.1, 0.5, 1, 2, 5], help='Myr (0 이상)')
    ap.add_argument('--mc', type=int, default=500); ap.add_argument('--bar-speed', type=float, default=39.0)
    a = ap.parse_args(argv)
    times = sorted(a.times)
    rows = predict(read_catalog(a.catalog), times, present_galaxy(times[-1], bar_speed=a.bar_speed), n_mc=a.mc)
    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: (f'{v:.6g}' if k not in ('ra_deg', 'dec_deg', 'l_deg', 'b_deg') and not isinstance(v, str) else (f'{v:.6f}' if not isinstance(v, str) else v)) for k, v in r.items()} for r in rows])
    print(f'{len(rows)} 행 -> {a.out}')

if __name__ == '__main__':
    main()
