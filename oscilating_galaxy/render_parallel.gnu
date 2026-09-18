set terminal pngcairo size 1600, 800 font "Arial,11"

set parametric
set dummy u, v
set urange [0.001:pi-0.001]
set vrange [0:2*pi]

set samples 120, 120
set isosamples 120, 120

if (!exists("s_frame")) s_frame = 0
if (!exists("e_frame")) e_frame = 120
if (!exists("total_frames")) total_frames = 120
if (!exists("Rmax")) Rmax = 1.8

t_max        = 10.0 * pi
dt           = t_max / total_frames

# ---------------------------------------------------------------------
# 3차원 구면/타원체 자가중력 파동 방정식
# ---------------------------------------------------------------------
# u: 극각 theta (0 -> pi: 상단 +z 에서 하단 -z 로의 3차원 대칭 폐곡면)
# v: 방위각 phi (0 -> 2*pi)

# 1. 반경 및 자가중력 수직 스케일 하이트 H(r)
R(u)         = Rmax * sin(u)
R_eff(u)     = R(u) + 0.01

# 수직 정역학 평형 z_0(R) (중심 팽대부 ~ 외곽 플레어링)
H_scale(u)   = 0.22 * exp(-(R(u)/0.4)**2) + 0.05 * exp(R(u)/1.5)

# 2. Lin-Shu 3D 밀도파 및 가우시안 소프트 경계
taper_olr(u) = 1.0 / (1.0 + exp((R(u) - R_olr) / dr_olr))
cut_edge(u)  = exp(-2.5 * (R(u)/Rmax)**2)

phase_spiral(u, v, t) = m*v - w_0*t + D*log(R_eff(u)/0.15)
rho_arm(u, v, t)      = eps * taper_olr(u) * cos(phase_spiral(u, v, t))
rho(u, v, t)          = exp(-R(u)/Rd) * (1.0 + rho_arm(u, v, t)) * cut_edge(u)

# 3. 3차원 S-Warp Bending Wave (수직 휨 파동)
z_m1(u, v, t)         = A_w1 * ((R(u)/Rmax)**2) * cos(v - w_p1*t)
z_m2(u, v, t)         = A_w2 * ((R(u)/Rmax)**3) * cos(2.0*v - w_p2*t)
z_warp(u, v, t)       = z_m1(u, v, t) + z_m2(u, v, t)

# 4. 3차원 공간 폐곡면 좌표계 (cos(u)에 의해 +z, -z 상하 대칭 자동 도출)
x(u, v)      = R(u) * cos(v)
y(u, v)      = R(u) * sin(v)
z(u, v, t)   = H_scale(u) * cos(u) + z_warp(u, v, t)

# ---------------------------------------------------------------------
# 파스텔 ARGB 투명도 매핑
# ---------------------------------------------------------------------
norm_r(r) = (r < rho_min) ? 0.0 : ((r > 1.1) ? 1.0 : (r - rho_min)/(1.1 - rho_min))

get_a(x) = (x <= 0.0) ? 255 : int(245.0 * exp(-2.0 * x))

get_r(x) = (x < 0.35) ? int(180.0 * (x / 0.35)**1.5) : 255
get_g(x) = (x < 0.35) ? int(190.0 * (x / 0.35) + 65.0) : \
           ((x < 0.70) ? int(245.0 - 175.0 * ((x - 0.35) / 0.35)) : int(70.0 * (1.0 - (x - 0.70) / 0.30)))
get_b(x) = (x < 0.35) ? 255 : \
           ((x < 0.70) ? int(255.0 * (1.0 - (x - 0.35) / 0.35)**1.5) : 0)

argb_vibrant(r) = \
    (get_a(norm_r(r)) * 16777216) + \
    (get_r(norm_r(r)) * 65536) + \
    (get_g(norm_r(r)) * 256) + \
    get_b(norm_r(r))

set pm3d depthorder transparent
unset colorbox
unset key

# ---------------------------------------------------------------------
# Multiplot 렌더링 루프
# ---------------------------------------------------------------------
do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set multiplot layout 1, 2 title sprintf("3D Symmetric Galactic Wave Dynamics (Time t = %.2f / %.2f)", t, t_max) font "Arial,13"
    
    # Left Pane: Top View
    set view equal xyz
    set xrange [-1.8:1.8]; set yrange [-1.8:1.8]; set zrange [-0.6:0.6]; set xyplane at -0.6
    set view 0, 0, 1.1, 1.0
    set title "Top View (Density Wave Arms)"
    splot '++' using (x(u,v)):(y(u,v)):(z(u,v,t)):(argb_vibrant(rho(u,v,t))) with pm3d fc rgb variable notitle
    
    # Right Pane: Side View (자연스러운 상하 대칭 볼륨)
    set xrange [-1.8:1.8]; set yrange [-1.8:1.8]; set zrange [-0.6:0.6]; set xyplane at -0.6
    set view 82, 15, 1.1, 1.0
    set title "Side View (True 3D Spheroidal Envelope & Warp)"
    splot '++' using (x(u,v)):(y(u,v)):(z(u,v,t)):(argb_vibrant(rho(u,v,t))) with pm3d fc rgb variable notitle
    
    unset multiplot
    set output
}