"""horizon.py - 별마다 '지평 시간' (예측을 언제까지 쓸 수 있는가) 을 계산한다.

사용:  python horizon.py stars.csv -o horizon.csv --theta 0.1 1

두 가지 불확실성을 따로 잰다.
  측정:  관측 오차를 흔든 몬테카를로의 하늘 위치 95% 반경  r95(t)
  모델:  기준 모델(막대 39)과 변형 모델들의 하늘 위치 차이 중 최댓값  m(t)
지평 시간 T(theta) = max(r95, m) 이 처음으로 theta [deg] 를 넘는 시각.
r95 는 단조 증가가 아니므로 (최접근 때 치솟았다가 내려온다) 넘는 '구간' 도 모두 기록한다.
주의: 변형 모델의 범위는 선택한 가정이며 실제 모델 오차의 상한이 아니다. 참값과의 비교가 아니다.
      stars.csv 에 비어 있는 오차는 0 으로 처리되므로 그 별의 측정 지평은 낙관적(긴) 값이다.
      theta 를 '구간' 으로 넘는 시각은 시간 격자 사이를 로그 보간한 값이다.
"""
import argparse, csv
import numpy as np
import sky_predict as sp

T_MAX = 100.0

def variants(t_end):
    """이름 -> 은하 모델. 나선팔 속도/위상의 폭(18~26, +-45도)은 시험용 가정이다."""
    def gal(bar_speed=39.0, spiral_kw=None, spiral=True, lmc=True):
        g = sp.present_galaxy(t_end, bar_speed=bar_speed, spiral=spiral, lmc=lmc)
        if spiral and spiral_kw:
            g.spiral = sp.LogSpiral(t_grow=(-2.0, -1.0), **spiral_kw)
        return g
    base = gal()
    return base, {
        '막대 53': gal(bar_speed=53.0),
        '나선 속도 18': gal(spiral_kw=dict(Omega=18.0)),
        '나선 속도 26': gal(spiral_kw=dict(Omega=26.0)),
        '나선 위상 -45도': gal(spiral_kw=dict(crest_deg=180.0)),
        '나선 위상 +45도': gal(spiral_kw=dict(crest_deg=270.0)),
        '나선 없음': gal(spiral=False),
        'LMC 없음': gal(lmc=False),
    }

def central(gal, star, t, max_step):
    return sp.sky_track(gal, *[star[f] for f in sp.FIELDS], t, max_step)

def time_grid(gal, star, t_max=T_MAX, n_log=300, max_step=0.05):
    """로그 격자 + 최접근 부근의 촘촘한 격자"""
    t = np.r_[0.0, np.geomspace(1e-3, t_max, n_log)]
    d = central(gal, star, t, max_step)['d'][:, 0]
    k = int(np.argmin(d))
    if 0 < k < len(t) - 1:
        fine = np.linspace(t[k-1], t[k+1], 401)                 # 1차: 최접근 시각 찾기
        df = central(gal, star, fine, max_step)['d'][:, 0]
        tc = fine[int(np.argmin(df))]
        s = central(gal, star, [tc], max_step)
        v = abs(s['vr'][0, 0]) + 4.740470446*np.hypot(s['mu_a'][0, 0], s['mu_d'][0, 0])*s['d'][0, 0]/1000   # km/s
        tau = max(s['d'][0, 0]/(v*1.0227), 2e-4)                # 통과 시간 척도 [Myr]  (1 km/s = 1.0227 pc/Myr)
        w = tau*np.sinh(np.linspace(-5, 5, 301))                # 최접근 근처일수록 촘촘
        t = np.union1d(t, tc + w[(tc + w > 0) & (tc + w < t_max)])
    return t

def intervals(t, y, theta):
    """y > theta 인 구간 목록 [(시작, 끝)]. 끝이 None 이면 계산 범위 끝까지 넘어 있음"""
    above = y > theta
    def cross(i):                                                # i-1 과 i 사이의 교차 시각
        y0, y1 = np.log(max(y[i-1], 1e-12)), np.log(max(y[i], 1e-12))
        f = (np.log(theta) - y0)/(y1 - y0)
        if t[i-1] <= 0: return t[i-1] + f*(t[i] - t[i-1])
        return np.exp(np.log(t[i-1]) + f*(np.log(t[i]) - np.log(t[i-1])))
    out, start = [], (0.0 if above[0] else None)
    for i in range(1, len(t)):
        if above[i] and not above[i-1]: start = cross(i)
        if not above[i] and above[i-1]: out.append((start, cross(i))); start = None
    if start is not None: out.append((start, None))
    return out

def analyse(star, n_mc=1000, seed=1, max_step=0.05, t_max=T_MAX, with_models=True, models=None):
    base, var = models or variants(t_max)
    t = time_grid(base, star, t_max, max_step=max_step)
    c = central(base, star, t, max_step)
    m = sp.monte_carlo(base, star, t, n=n_mc, seed=seed, max_step=max_step)
    sep = sp.separation(m['ra'], m['dec'], c['ra'], c['dec'])
    res = dict(t=t, d=c['d'][:, 0], r95=np.percentile(sep, 95, axis=1))
    if with_models:
        res['var'] = {}
        for name, g in var.items():
            s = central(g, star, t, max_step)
            res['var'][name] = sp.separation(s['ra'][:, 0], s['dec'][:, 0], c['ra'][:, 0], c['dec'][:, 0])
        res['model'] = np.max(list(res['var'].values()), axis=0)
        ra_l, de_l = sp.linear_pm(star['ra_deg'], star['dec_deg'], star['pmra_masyr'], star['pmdec_masyr'], t)
        res['linear'] = sp.separation(ra_l[:, 0], de_l[:, 0], c['ra'][:, 0], c['dec'][:, 0])
        sl = sp.straight_line(*[star[f] for f in sp.FIELDS], t)
        res['straight'] = sp.separation(sl['ra'][:, 0], sl['dec'][:, 0], c['ra'][:, 0], c['dec'][:, 0])
    return res

def first(t, y, theta):
    iv = intervals(t, y, theta)
    return iv[0][0] if iv else None

def summarise(star, res, thetas):
    rows = []
    t = res['t']
    for th in thetas:
        iv = intervals(t, res['r95'], th)
        both = np.maximum(res['r95'], res['model'])
        T = first(t, both, th)
        cause = ''
        if T is not None:
            i = min(np.searchsorted(t, T), len(t) - 1)
            if res['r95'][i] >= res['model'][i]: cause = '측정 오차'
            else: cause = '모델: ' + max(res['var'], key=lambda k: res['var'][k][i])
        rows.append(dict(name=star['name'], theta_deg=th, horizon_myr=T, limited_by=cause,
                         meas_first_myr=first(t, res['r95'], th),
                         meas_intervals='; '.join(f'{a:.4g}~' + (f'{b:.4g}' if b is not None else f'>{t[-1]:g}') for a, b in iv),
                         model_first_myr=first(t, res['model'], th),
                         linear_pm_first_myr=first(t, res['linear'], th),
                         straight_line_first_myr=first(t, res['straight'], th),
                         meas_r95_max_deg=res['r95'].max(), missing_errors=' '.join(star['missing_err'])))
    return rows

def main(argv=None):
    ap = argparse.ArgumentParser(description='별별 지평 시간')
    ap.add_argument('catalog'); ap.add_argument('-o', '--out', default='horizon.csv')
    ap.add_argument('--theta', type=float, nargs='+', default=[0.1, 1.0]); ap.add_argument('--mc', type=int, default=1000)
    a = ap.parse_args(argv)
    models = variants(T_MAX)
    rows = []
    for s in sp.read_catalog(a.catalog):
        rows += summarise(s, analyse(s, n_mc=a.mc, models=models), a.theta)
    with open(a.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader()
        w.writerows([{k: ('' if v is None else f'{v:.4g}' if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print(f'{len(rows)} 행 -> {a.out}  (빈 칸 = {T_MAX:g} Myr 안에는 넘지 않음)')

if __name__ == '__main__':
    main()
