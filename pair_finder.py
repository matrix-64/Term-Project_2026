#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pair_finder.py  --  하늘 위에서 겹쳐 보이는 별 쌍 찾기

  1) 지금 겹쳐 보이는 쌍(각거리 < theta_now)을 찾아서 '쌍성 후보'와 '광학 이중성(우연한 겹침) 후보'로 분류하고,
     앞으로 몇 년 뒤에 얼마나 벌어지는지 보여준다.
  2) 지금은 떨어져 있지만 앞으로(또는 과거에) 하늘에서 eps 안으로 가까워지는 쌍(겹침)을 찾는다.

운동 모델: 각 별의 하늘 위 고유운동(등속 직선)만 쓴다. 수십~수백 년 단위에서는 충분하다
(은하 중력은 필요 없다. 별과 태양의 곡선 운동이 하늘 위치를 바꾸기 시작하는 것은 약 0.5 Myr 이후).
시차 운동(연주 시차)과 가속(원근 효과)은 무시한다 -> 1 pc 안팎의 아주 가까운 별에서는 정확하지 않다.

사용 예 (Gaia DR3 CSV, 열 이름이 Gaia 기본값일 때):
    python pair_finder.py gaia_100pc.csv --out pairs.csv
    python pair_finder.py gaia.csv --theta-now 10 --eps-future 3 --years 100 --past-years 50
    python pair_finder.py gaia.csv --col ra=RA_ICRS --col dec=DE_ICRS      # 열 이름이 다를 때
    python pair_finder.py --selftest                                       # 가상 표본으로 자체 검증

필요한 열: ra, dec [deg], parallax [mas], pmra (=mu_alpha*) [mas/yr], pmdec [mas/yr].
있으면 쓰는 열: source_id, parallax_error, pmra_error, pmdec_error, ruwe, phot_g_mean_mag.
필요한 패키지: numpy, scipy.
"""
import argparse, csv, sys, time
import numpy as np
from scipy.spatial import cKDTree

ASEC = np.pi/180/3600            # 1 arcsec [rad]
K_KMS = 4.740470446              # (mas/yr)*kpc -> km/s
COLS = dict(id='source_id', ra='ra', dec='dec', plx='parallax', pmra='pmra', pmdec='pmdec',
            plx_err='parallax_error', pmra_err='pmra_error', pmdec_err='pmdec_error', ruwe='ruwe', gmag='phot_g_mean_mag')


# ------------------------------------------------------------------ 입출력
def _f(x):
    try: return float(x)
    except (TypeError, ValueError): return np.nan

def load_catalog(path, cols=None, max_ruwe=1.4):
    cols = dict(COLS, **(cols or {}))
    with open(path, newline='', encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    if not rows: raise SystemExit('빈 CSV')
    for k in ('ra', 'dec', 'plx', 'pmra', 'pmdec'):
        if cols[k] not in rows[0]: raise SystemExit(f"필수 열 '{cols[k]}' 이(가) 없습니다. --col {k}=<열 이름> 으로 지정하세요. 열: {list(rows[0])[:15]}")
    get = lambda k: np.array([_f(r.get(cols[k])) for r in rows]) if cols[k] in rows[0] else np.full(len(rows), np.nan)
    cat = dict(id=np.array([r.get(cols['id'], str(i)) for i, r in enumerate(rows)]),
               ra=get('ra'), dec=get('dec'), plx=get('plx'), pmra=get('pmra'), pmdec=get('pmdec'),
               plx_err=get('plx_err'), pmra_err=get('pmra_err'), pmdec_err=get('pmdec_err'),
               ruwe=get('ruwe'), gmag=get('gmag'))
    ok = np.isfinite(cat['ra']) & np.isfinite(cat['dec']) & np.isfinite(cat['pmra']) & np.isfinite(cat['pmdec'])
    if np.isfinite(cat['ruwe']).any(): ok &= ~(cat['ruwe'] > max_ruwe)
    return {k: v[ok] for k, v in cat.items()}


# ------------------------------------------------------------------ 기하
def basis(ra_deg, dec_deg):
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    p = np.stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)], -1)
    ea = np.stack([-np.sin(ra), np.cos(ra), 0*ra], -1)
    ed = np.stack([-np.sin(dec)*np.cos(ra), -np.sin(dec)*np.sin(ra), np.cos(dec)], -1)
    return p, ea, ed

class Sky:
    # 에포크의 방향 벡터 p 와 고유운동 벡터 mu [rad/yr] 를 들고 있다. 시각 t [yr, 에포크 기준]의 방향은 p + mu t (정규화)
    def __init__(self, cat):
        self.p, ea, ed = basis(cat['ra'], cat['dec'])
        self.mu = (cat['pmra'][:, None]*ea + cat['pmdec'][:, None]*ed)*1e-3*ASEC
        self.mu_as = np.hypot(cat['pmra'], cat['pmdec'])*1e-3                      # arcsec/yr
    def at(self, t):
        q = self.p + self.mu*t
        return q/np.linalg.norm(q, axis=1, keepdims=True)

def sep_arcsec(qa, qb):
    # 각거리 [arcsec]. 아주 작은 각에서도 정확하도록 atan2 사용
    cr = np.linalg.norm(np.cross(qa, qb), axis=-1); dt = np.sum(qa*qb, axis=-1)
    return np.arctan2(cr, dt)/ASEC

def chord(arcsec): return 2*np.sin(np.asarray(arcsec)*ASEC/2)


# ------------------------------------------------------------------ 쌍 탐색
def pairs_now(sky, t_now, theta):
    return cKDTree(sky.at(t_now)).query_pairs(chord(theta), output_type='ndarray')

def refine(sky, pairs, t_lo, t_hi):
    # 쌍마다 방향 벡터 차이의 선형 모델로 최소 각거리 시각을 구하고 [t_lo, t_hi] 로 자른 뒤 정확한 각거리로 다시 잰다
    a, b = pairs[:, 0], pairs[:, 1]
    D0 = sky.p[b] - sky.p[a]; Dm = sky.mu[b] - sky.mu[a]
    den = np.sum(Dm*Dm, axis=1)
    ts = np.where(den > 0, -np.sum(D0*Dm, axis=1)/np.where(den > 0, den, 1), 0.0)
    ts = np.clip(ts, t_lo, t_hi)
    d = np.empty(len(ts))
    for k0 in range(0, len(ts), 200000):                                              # 메모리 때문에 나눠서
        s = slice(k0, k0 + 200000)
        qa = sky.p[a[s]] + sky.mu[a[s]]*ts[s, None]; qb = sky.p[b[s]] + sky.mu[b[s]]*ts[s, None]
        d[s] = sep_arcsec(qa/np.linalg.norm(qa, axis=1, keepdims=True), qb/np.linalg.norm(qb, axis=1, keepdims=True))
    return ts, d

def find_conjunctions(sky, t_lo, t_hi, eps, dt=1.0, fast_cut=3.0):
    # [t_lo, t_hi] 동안 한 번이라도 각거리 < eps 가 되는 쌍. 시간 간격 dt 마다 KD-tree 로 후보를 모으고 정확히 다시 잰다.
    # 후보 반경 = eps + (두 별이 dt/2 동안 움직이는 최대 거리). 빠른 별(> fast_cut arcsec/yr)은 따로 처리해서 놓치지 않는다.
    mu_as = sky.mu_as; fast = np.where(mu_as > fast_cut)[0]
    dmax_slow = fast_cut*dt/2; dmax_all = (mu_as.max() if len(mu_as) else 0)*dt/2
    cand = set()
    for t in np.arange(t_lo, t_hi + dt, dt):
        t = min(t, t_hi); q = sky.at(t); tree = cKDTree(q)
        for pr in tree.query_pairs(chord(eps + 2*dmax_slow), output_type='ndarray'): cand.add((int(pr[0]), int(pr[1])))
        for i in fast:
            r = eps + mu_as[i]*dt/2 + dmax_all
            for j in tree.query_ball_point(q[i], chord(r)):
                if j != i: cand.add((min(i, int(j)), max(i, int(j))))
    if not cand: return np.zeros((0, 2), int), np.zeros(0), np.zeros(0)
    pr = np.array(sorted(cand)); ts, d = refine(sky, pr, t_lo, t_hi); k = d < eps
    return pr[k], ts[k], d[k]


# ------------------------------------------------------------------ 분류
def classify(cat, i, j, sep_as, mtot=2.0, nsig=3.0, plx_sys=0.02, min_snr=5.0):
    # 쌍성 후보인가 광학 이중성 후보인가: 시차가 같고, 고유운동 차이가 궤도 운동으로 설명되는 범위 안인가
    pa, pb = cat['plx'][i], cat['plx'][j]
    if not (np.isfinite(pa) and np.isfinite(pb) and pa > 0 and pb > 0): return '판정불가(시차 없음)', np.nan, np.nan, np.nan
    ea, eb = cat['plx_err'][i], cat['plx_err'][j]
    if np.isfinite(ea) and np.isfinite(eb) and (pa/ea < min_snr or pb/eb < min_snr): return '판정불가(시차 정밀도 낮음)', np.nan, np.nan, np.nan
    sig_p = np.sqrt((ea if np.isfinite(ea) else 0)**2 + (eb if np.isfinite(eb) else 0)**2 + 2*plx_sys**2)
    dplx = abs(pa - pb); pm = 0.5*(pa + pb)
    s_au = sep_as*1000.0/pm                                                         # 투영 거리 [AU] = 각거리["] * 거리[pc]
    v_max = 29.78*np.sqrt(2.0*mtot/s_au)                                            # 속박 쌍의 최대 상대속도 [km/s]
    dmu_orb = v_max*pm/K_KMS                                                        # [mas/yr]
    dmu = np.hypot(cat['pmra'][i] - cat['pmra'][j], cat['pmdec'][i] - cat['pmdec'][j])
    e = [cat['pmra_err'][i], cat['pmdec_err'][i], cat['pmra_err'][j], cat['pmdec_err'][j]]
    sig_m = np.sqrt(np.nansum(np.square(e))) if np.isfinite(e).any() else 0.0
    ok_p = dplx <= nsig*sig_p; ok_m = dmu <= dmu_orb + nsig*sig_m
    lab = '쌍성 후보' if (ok_p and ok_m) else ('광학 이중성 후보' + ('(시차 다름)' if not ok_p else '') + ('(고유운동 다름)' if not ok_m else ''))
    return lab, dplx/sig_p, dmu, dmu_orb


# ------------------------------------------------------------------ 전체 실행
def run(cat, epoch=2016.0, now=2026.9, theta_now=10.0, eps_future=5.0, years=100.0, past_years=0.0, dt=1.0, mtot=2.0, verbose=True):
    sky = Sky(cat); t_now = now - epoch; out = []; T0 = time.time()
    gid = lambda k: str(cat['id'][k])
    # (1) 지금 겹쳐 보이는 쌍
    pr = pairs_now(sky, t_now, theta_now)
    for a, b in pr:
        qa, qb = sky.at(t_now)[a], sky.at(t_now)[b]; s0 = sep_arcsec(qa, qb)
        lab, dp, dmu, dmo = classify(cat, a, b, s0, mtot)
        row = dict(종류='지금 겹침', id_a=gid(a), id_b=gid(b), ra_a=cat['ra'][a], dec_a=cat['dec'][a], 현재_각거리=s0, 분류=lab,
                   시차차이_sigma=dp, 고유운동차이=dmu, 궤도로_가능한_최대=dmo, 최소각거리=s0, 최소각거리_연도=now)
        for dy in (10, 50, 100):
            row[f'{dy}년후_각거리'] = float(sep_arcsec(sky.at(t_now + dy)[a], sky.at(t_now + dy)[b]))
        out.append(row)
    n_now = len(pr)
    # (2) 앞으로(과거로) 겹치는 쌍
    cp, ts, ds = find_conjunctions(sky, t_now - past_years, t_now + years, eps_future, dt)
    n_conj = 0
    for (a, b), tm, dm in zip(cp, ts, ds):
        s0 = float(sep_arcsec(sky.at(t_now)[a], sky.at(t_now)[b]))
        if s0 < theta_now: continue                                                  # 지금 이미 겹친 쌍은 (1)에서 다룸
        lab, dp, dmu, dmo = classify(cat, a, b, max(dm, 0.05), mtot)
        row = dict(종류='미래 겹침' if tm > t_now else '과거 겹침', id_a=gid(a), id_b=gid(b), ra_a=cat['ra'][a], dec_a=cat['dec'][a],
                   현재_각거리=s0, 분류=lab, 시차차이_sigma=dp, 고유운동차이=dmu, 궤도로_가능한_최대=dmo, 최소각거리=float(dm), 최소각거리_연도=epoch + float(tm))
        for dy in (10, 50, 100):
            row[f'{dy}년후_각거리'] = float(sep_arcsec(sky.at(t_now + dy)[a], sky.at(t_now + dy)[b]))
        out.append(row); n_conj += 1
    if verbose:
        print(f'별 {len(cat["ra"])}개, 기준 시각 {now:.1f} (에포크 {epoch:.1f}). 지금 {theta_now:g}" 안 쌍: {n_now}개, '
              f'{now - past_years:.0f}~{now + years:.0f}년에 {eps_future:g}" 안으로 가까워지는 쌍: {n_conj}개  ({time.time() - T0:.1f}s)')
    return out

def write_csv(rows, path):
    if not rows: print('결과가 없습니다.'); return
    keys = list(rows[0].keys())
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader()
        for r in rows: w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    print('저장:', path, f'({len(rows)}행)')

def summarize(rows):
    now = [r for r in rows if r['종류'] == '지금 겹침']
    if now:
        n_b = sum(r['분류'].startswith('쌍성') for r in now); n_o = sum(r['분류'].startswith('광학') for r in now)
        print(f'지금 겹친 쌍 {len(now)}개 중: 쌍성 후보 {n_b}, 광학 이중성 후보 {n_o}, 판정불가 {len(now) - n_b - n_o}')
        opt = [r for r in now if r['분류'].startswith('광학')]
        if opt: print(f'  광학 이중성 후보의 각거리 중앙값: 지금 {np.median([r["현재_각거리"] for r in opt]):.1f}"  ->  10년 후 {np.median([r["10년후_각거리"] for r in opt]):.1f}"  ->  100년 후 {np.median([r["100년후_각거리"] for r in opt]):.1f}"')
    fut = [r for r in rows if r['종류'] != '지금 겹침']
    if fut:
        fut.sort(key=lambda r: r['최소각거리'])
        print('가장 가까이 겹치는 쌍 (최대 5개):')
        for r in fut[:5]: print(f'  {r["종류"]} {r["id_a"]} / {r["id_b"]}: {r["최소각거리_연도"]:.1f}년에 {r["최소각거리"]:.2f}"  [{r["분류"]}]')


# ------------------------------------------------------------------ 자체 검증 (가상 표본, 정답을 알고 있음)
def _mock_field(N, rng, patch=None, rmax=100.0, sigv=40.0):
    r = rmax*rng.random(N)**(1/3)
    if patch is None:
        u = rng.normal(size=(N, 3)); u /= np.linalg.norm(u, axis=1)[:, None]
    else:                                                                            # 작은 하늘 영역(밀도를 높여 검증용으로)
        ra = rng.uniform(0, patch, N); dec = rng.uniform(-patch/2, patch/2, N); u = basis(ra, dec)[0]
    pos = u*r[:, None]; vel = rng.normal(0, sigv, (N, 3))
    return pos, vel

def _to_cat(pos, vel, epoch_noise, rng, plx_err=0.05, pm_err=0.05, ids=None):
    # 에포크의 3D 위치/속도 -> 관측 열 (잡음 포함). 속도는 pc/yr 아님: km/s
    d = np.linalg.norm(pos, axis=1); u = pos/d[:, None]
    ra = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 360; dec = np.degrees(np.arcsin(u[:, 2]))
    _, ea, ed = basis(ra, dec); plx = 1000.0/d
    pmra = np.sum(vel*ea, 1)*plx/K_KMS; pmdec = np.sum(vel*ed, 1)*plx/K_KMS
    n = len(d); e1 = np.full(n, plx_err); e2 = np.full(n, pm_err)
    return dict(id=np.array(ids if ids is not None else [f'm{i}' for i in range(n)]), ra=ra, dec=dec,
                plx=plx + rng.normal(0, plx_err, n), pmra=pmra + rng.normal(0, pm_err, n), pmdec=pmdec + rng.normal(0, pm_err, n),
                plx_err=e1, pmra_err=e2, pmdec_err=e2, ruwe=np.ones(n), gmag=np.full(n, 12.0))

def selftest():
    rng = np.random.default_rng(7); K = 1.0227e-6                                    # km/s -> pc/yr
    ok_all = True
    # ---- 검사 1: 전수(brute force) 조사와 같은 쌍을 찾는가 (밀도를 높인 작은 하늘 영역)
    N = 2500; pos, vel = _mock_field(N, rng, patch=4.0)
    cat = _to_cat(pos, vel, 0, rng); sky = Sky(cat); T = 100.0; eps = 30.0
    pr, ts, ds = find_conjunctions(sky, 0.0, T, eps, dt=1.0)
    found = {tuple(p) for p in pr}
    grid = np.linspace(0, T, 1001); best = np.full((N, N), np.inf)
    for t in grid:
        q = sky.at(t); c = np.clip(q@q.T, -1, 1); best = np.minimum(best, np.degrees(np.arccos(c))*3600)
    iu = np.triu_indices(N, 1); truth = {(int(a), int(b)) for a, b in zip(*iu) if best[a, b] < eps}
    miss = truth - found; extra = found - truth
    print(f'[검사 1] 전수 조사 {len(truth)}쌍, 도구가 찾은 쌍 {len(found)}개, 놓친 쌍 {len(miss)}, 더 찾은 쌍 {len(extra)} (격자 간격 0.1년 때문에 경계 근처 1~2쌍 차이 허용)')
    ok_all &= (len(miss) <= 2 and len(extra) <= 2 and len(truth) > 10)
    # ---- 검사 2: 심어 둔 쌍을 올바르게 분류하고 찾는가 (전 하늘, 33만 개 + 심은 쌍)
    N = 330000; pos, vel = _mock_field(N, rng)
    n_b, n_o, n_f = 150, 100, 100
    idx = rng.choice(N, n_b + n_o, replace=False); A = idx[:n_b]; Ao = idx[n_b:n_b + n_o]
    def offset_pos(pa, s_arcsec, ang, d_new=None):
        u = pa/np.linalg.norm(pa); e1 = np.cross(u, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e2 = np.cross(u, e1)
        v = u + s_arcsec*ASEC*(np.cos(ang)*e1 + np.sin(ang)*e2); v /= np.linalg.norm(v)
        return v*(np.linalg.norm(pa) if d_new is None else d_new)
    new_pos, new_vel, tags = [], [], []
    for a in A:                                                                      # 진짜 쌍성: 같은 거리, 같은 속도(+궤도 운동 ~0.3 km/s), 각거리 2~9"
        pb = offset_pos(pos[a], rng.uniform(2, 9), rng.uniform(0, 6.28)); new_pos.append(pb); new_vel.append(vel[a] + rng.normal(0, 0.3, 3)); tags.append('B')
    for a in Ao:                                                                     # 광학 이중성: 지금 < 4" 에 있지만 거리와 속도가 무관한 별
        d_new = 100*rng.random()**(1/3); pb = offset_pos(pos[a], rng.uniform(0.5, 4), rng.uniform(0, 6.28), d_new)
        new_pos.append(pb); new_vel.append(rng.normal(0, 40, 3)); tags.append('O')
    t_c = rng.uniform(20, 80, n_f)                                                   # 미래 겹침: t_c 년 뒤에 0.3~1.5" 로 접근 (가까운 빠른 별이라 지금은 수십 " 떨어져 있음)
    near = np.where(np.linalg.norm(pos, axis=1) < 40)[0]; Af = rng.choice(near, n_f, replace=False)
    for a, tc in zip(Af, t_c):
        d_new = 40*rng.random()**(1/3); vb = rng.normal(0, 60, 3)
        pa_t = pos[a] + vel[a]*K*tc                                                  # A 의 tc 년 뒤 위치
        pb_t = offset_pos(pa_t, rng.uniform(0.3, 1.5), rng.uniform(0, 6.28), d_new)  # B 가 tc 에 있어야 할 위치
        new_pos.append(pb_t - vb*K*tc); new_vel.append(vb); tags.append('F')         # 에포크로 되돌림
    pos2 = np.vstack([pos, np.array(new_pos)]); vel2 = np.vstack([vel, np.array(new_vel)])
    ids = [f'f{i}' for i in range(N)] + [f'{t}{k}' for k, t in enumerate(tags)]
    cat = _to_cat(pos2, vel2, 0, rng, ids=ids)
    rows = run(cat, epoch=0.0, now=0.0, theta_now=10.0, eps_future=3.0, years=100.0, verbose=True)
    now_rows = [r for r in rows if r['종류'] == '지금 겹침']
    isB = lambda r: r['id_b'].startswith('B') or r['id_a'].startswith('B'); isO = lambda r: r['id_b'].startswith('O') or r['id_a'].startswith('O')
    b_found = [r for r in now_rows if isB(r)]; o_found = [r for r in now_rows if isO(r)]
    b_ok = sum(r['분류'].startswith('쌍성') for r in b_found); o_ok = sum(r['분류'].startswith('광학') for r in o_found)
    print(f'[검사 2a] 심은 쌍성 {n_b}개 중 {len(b_found)}개 발견, 그중 쌍성으로 분류 {b_ok}개 (재현율 {b_ok/n_b:.0%})')
    print(f'[검사 2b] 심은 광학 이중성 {n_o}개 중 {len(o_found)}개 발견, 그중 광학으로 분류 {o_ok}개 (재현율 {o_ok/n_o:.0%})')
    o_ok_sep = [r for r in o_found if r['분류'].startswith('광학')]
    if o_ok_sep: print(f'          광학 이중성의 각거리 중앙값: 지금 {np.median([r["현재_각거리"] for r in o_ok_sep]):.1f}" -> 100년 후 {np.median([r["100년후_각거리"] for r in o_ok_sep]):.0f}"')
    bsep = [r['100년후_각거리'] for r in b_found if r['분류'].startswith('쌍성')]
    print(f'          쌍성의 각거리 중앙값: 지금 {np.median([r["현재_각거리"] for r in b_found]):.1f}" -> 100년 후 {np.median(bsep):.1f}"  (벌어지지 않아야 함)')
    # 독립 정답: 정확한 3차원 위치로 0.05년 격자에서 각거리를 재서, 지금은 떨어져 있고(>=theta_now) 앞으로 < eps 가 되는 쌍
    grid = np.arange(0, 100.001, 0.05); F_pos = np.array(new_pos[n_b + n_o:]); F_vel = np.array(new_vel[n_b + n_o:]); truth = {}
    for k, a in enumerate(Af):
        pa = pos[a][None, :] + vel[a][None, :]*K*grid[:, None]; pb = F_pos[k][None, :] + F_vel[k][None, :]*K*grid[:, None]
        ss = sep_arcsec(pa/np.linalg.norm(pa, axis=1, keepdims=True), pb/np.linalg.norm(pb, axis=1, keepdims=True))
        if ss[0] >= 10.0 and ss.min() < 3.0 and grid[ss.argmin()] > 0.05: truth[k] = (ss.min(), grid[ss.argmin()])
    got = {}
    for r in rows:
        if r['종류'] == '미래 겹침':
            for nm in (r['id_a'], r['id_b']):
                if nm.startswith('F'): got[int(nm[1:]) - (n_b + n_o)] = (r['최소각거리'], r['최소각거리_연도'])
    hit = [k for k in truth if k in got]
    dt_err = [abs(got[k][1] - truth[k][1]) for k in hit]; dd_err = [abs(got[k][0] - truth[k][0]) for k in hit]
    rec = len(hit)/max(len(truth), 1)
    print(f'[검사 2c] 독립 정답의 미래 겹침 {len(truth)}쌍(심은 {n_f}쌍 중 지금 >=10" 이고 앞으로 <3" 가 되는 쌍) 중 {len(hit)}쌍 발견 (재현율 {rec:.0%}), '
          f'최소 시각 오차 중앙값 {np.median(dt_err):.2f}년, 최소 각거리 오차 중앙값 {np.median(dd_err):.3f}"')
    ok_all &= (b_ok/n_b > 0.9 and o_ok/n_o > 0.8 and len(truth) >= 30 and rec > 0.95 and np.median(bsep) < 12)
    print('\n자체 검증:', '통과' if ok_all else '실패 (위 수치를 확인)')
    return ok_all


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description='하늘에서 겹쳐 보이는 별 쌍 찾기 (쌍성/광학 이중성 분류, 미래·과거 겹침 탐색)')
    ap.add_argument('csv', nargs='?', help='Gaia 형식 CSV')
    ap.add_argument('--selftest', action='store_true', help='가상 표본으로 자체 검증')
    ap.add_argument('--epoch', type=float, default=2016.0, help='카탈로그 에포크 (Gaia DR3: 2016.0)')
    ap.add_argument('--now', type=float, default=2026.9, help='"지금" 시각 (연도)')
    ap.add_argument('--theta-now', type=float, default=10.0, help='지금 겹친 것으로 볼 각거리 ["]')
    ap.add_argument('--eps-future', type=float, default=5.0, help='미래/과거 겹침으로 볼 최소 각거리 ["]')
    ap.add_argument('--years', type=float, default=100.0, help='앞으로 탐색할 기간 [년]')
    ap.add_argument('--past-years', type=float, default=0.0, help='과거로 탐색할 기간 [년]')
    ap.add_argument('--dt', type=float, default=1.0, help='후보 탐색 시간 간격 [년]')
    ap.add_argument('--mass', type=float, default=2.0, help='쌍의 총질량 가정 [Msun] (쌍성 판정의 궤도 속도 상한)')
    ap.add_argument('--max-ruwe', type=float, default=1.4)
    ap.add_argument('--col', action='append', default=[], help='열 이름 지정: key=이름 (key: id, ra, dec, plx, pmra, pmdec, plx_err, pmra_err, pmdec_err, ruwe, gmag)')
    ap.add_argument('--out', default='pairs.csv')
    a = ap.parse_args(argv)
    if a.selftest: sys.exit(0 if selftest() else 1)
    if not a.csv: ap.error('CSV 파일을 주거나 --selftest 를 쓰세요')
    import os
    if not os.path.exists(a.csv): sys.exit(f'파일을 찾을 수 없습니다: {a.csv}')
    cols = dict(c.split('=', 1) for c in a.col)
    cat = load_catalog(a.csv, cols, a.max_ruwe)
    rows = run(cat, a.epoch, a.now, a.theta_now, a.eps_future, a.years, a.past_years, a.dt, a.mass)
    summarize(rows); write_csv(rows, a.out)

if __name__ == '__main__':
    main()
