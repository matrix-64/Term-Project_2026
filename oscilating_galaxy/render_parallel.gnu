set terminal pngcairo size 1800, 600 font "Arial,11"

set parametric
set dummy u, v
set urange [0.001:1.0]
set vrange [0:2*pi]

set samples 120, 120
set isosamples 120, 120

# ---------------------------------------------------------------------
# Config 변수 수신 및 dt 연산
# ---------------------------------------------------------------------
if (!exists("t_max"))        t_max = 10.0 * pi
if (!exists("total_frames")) total_frames = 240
if (!exists("s_frame"))      s_frame = 0
if (!exists("e_frame"))      e_frame = total_frames - 1

dt = t_max / total_frames

if (!exists("Rmax"))    Rmax = 1.8
if (!exists("z0"))      z0 = 0.04
if (!exists("R_flare")) R_flare = 1.2
if (!exists("A_w1"))    A_w1 = 0.08
if (!exists("A_w2"))    A_w2 = 0.03
if (!exists("Rd"))      Rd = 0.45

# ---------------------------------------------------------------------
# 은하 슬림화 및 수직 프로파일 재설정 (층 분리 방지)
# ---------------------------------------------------------------------
R(u)         = Rmax * u
R_eff(u)     = R(u) + 0.01

# 두께 비율을 현실적으로 정돈 (팽대부 0.14, 원반 0.03)
H_bulge(u)   = 0.14 * exp(-((u/0.22)**2))
H_disk(u)    = z0 * exp(-R(u)/Rd) + 0.015 * exp(R(u)/R_flare)
H_scale(u)   = H_bulge(u) + H_disk(u)

# 5개의 촘촘한 밀착 레이어 (dz: -1.0 ~ 1.0)
dz(k)        = -1.0 + (k - 1) * 0.5
W_dz(k)      = exp(-1.8 * (dz(k)**2))

taper_olr(u) = 1.0 / (1.0 + exp((R(u) - R_olr) / dr_olr))
cut_edge(u)  = exp(-1.8 * (u**2))

phase_spiral(u, v, t) = m*v - w_0*t + D*log(R_eff(u)/0.15)
rho_arm(u, v, t)      = (eps * 1.2) * taper_olr(u) * cos(phase_spiral(u, v, t))

# 체적 밀도 및 Top View 면밀도
rho_3d(u, v, k, t)    = exp(-R(u)/Rd) * (1.0 + rho_arm(u, v, t)) * cut_edge(u) * W_dz(k)
rho_top(u, v, t)      = exp(-R(u)/Rd) * (1.0 + rho_arm(u, v, t)) * cut_edge(u)

z_m1(u, v, t)         = A_w1 * (u**2) * cos(v - w_p1*t)
z_warp(u, v, t)       = z_m1(u, v, t) + A_w2 * (u**3) * cos(2.0*v - w_p2*t)

x(u, v)         = R(u) * cos(v)
y(u, v)         = R(u) * sin(v)
z_k(u, v, k, t) = z_warp(u, v, t) + dz(k) * H_scale(u)

# ---------------------------------------------------------------------
# 저밀도 투영 복원 및 연속 알파 함수
# ---------------------------------------------------------------------
# 제곱근 스케일링으로 Faint outer arms 감쇄 방지
norm_r(r) = (r <= 0.0) ? 0.0 : ((r >= 1.0) ? 1.0 : r**0.5)

# 하드컷 제거, 매끄러운 투명도 맵핑 (Gnuplot: 255 투명, 0 불투명)
get_a(x)  = int(230.0 * (1.0 - (x**0.35)))

get_r(x)  = (x < 0.30) ? int(120.0 + 40.0 * (x/0.30)) : \
            ((x < 0.55) ? int(160.0 + 95.0 * ((x-0.30)/0.25)) : 255)

get_g(x)  = (x < 0.30) ? int(195.0 + 30.0 * (x/0.30)) : \
            ((x < 0.55) ? 225 : \
            ((x < 0.80) ? int(225.0 - 110.0 * ((x-0.55)/0.25)) : \
            int(115.0 - 25.0 * ((x-0.80)/0.20))))

get_b(x)  = (x < 0.30) ? 255 : \
            ((x < 0.55) ? int(255.0 - 145.0 * ((x-0.30)/0.25)) : \
            ((x < 0.80) ? int(110.0 - 20.0 * ((x-0.55)/0.25)) : \
            int(90.0 - 20.0 * ((x-0.80)/0.20))))

argb_vibrant(r) = \
    (get_a(norm_r(r)) * 16777216) + \
    (get_r(norm_r(r)) * 65536) + \
    (get_g(norm_r(r)) * 256) + \
    get_b(norm_r(r))

set pm3d depthorder transparent
unset colorbox
unset key

# ---------------------------------------------------------------------
# Multiplot 3분할 렌더링 루프
# ---------------------------------------------------------------------
do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set multiplot layout 1, 3 title sprintf("3D Volumetric Galactic Dynamics (Time t = %.2f / %.2f)", t, t_max) font "Arial,13"
    
    # 1. Top View (외곽 원반까지 전체 표현된 2D 면밀도)
    set size ratio 1.0
    set xrange [-1.8:1.8]; set yrange [-1.8:1.8]; set zrange [-0.5:0.5]; set xyplane at -0.5
    set view 0, 0, 1.1, 1.0
    set title "Top View"
    splot '++' using (x(u,v)):(y(u,v)):(z_warp(u,v,t)):(argb_vibrant(rho_top(u,v,t))) with pm3d fc rgb variable notitle
    
    # 2. Edge-On Side View (매끄럽게 포개진 3D 볼륨 프로파일)
    set size ratio 0.3
    set xrange [-1.8:1.8]; set yrange [-1.8:1.8]; set zrange [-0.5:0.5]; set xyplane at -0.5
    set view 90, 0, 1.1, 1.0
    set title "Edge-On Side View"
    splot for [k=1:5] '++' using (x(u,v)):(y(u,v)):(z_k(u,v,k,t)):(argb_vibrant(rho_3d(u,v,k,t))) with pm3d fc rgb variable notitle
    
    # 3. 3D Perspective View (휘어짐과 팽대부가 조화된 입체 뷰)
    set size ratio 0.8
    set xrange [-1.8:1.8]; set yrange [-1.8:1.8]; set zrange [-0.5:0.5]; set xyplane at -0.5
    set view 65, 35, 1.1, 1.0
    set title "3D Perspective View"
    splot for [k=1:5] '++' using (x(u,v)):(y(u,v)):(z_k(u,v,k,t)):(argb_vibrant(rho_3d(u,v,k,t))) with pm3d fc rgb variable notitle
    
    unset multiplot
    set output
}