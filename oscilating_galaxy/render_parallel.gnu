set terminal pngcairo size 1600, 800 font "Arial,11"

set parametric
set dummy u, v
set urange [0.001:1.0]
set vrange [0:2*pi]

set samples 150, 150
set isosamples 150, 150

# 파이썬 인자가 없을 경우 기본값 세팅
if (!exists("s_frame")) s_frame = 0
if (!exists("e_frame")) e_frame = 120
if (!exists("total_frames")) total_frames = 120
if (!exists("Rmax")) Rmax = 1.6

t_max        = 10.0 * pi
dt           = t_max / total_frames

# ---------------------------------------------------------------------
# 은하역학 물리 함수 (유저 원본 유지)
# ---------------------------------------------------------------------
R(u)       = Rmax * u
R_eff(u)   = R(u) + 0.01

Z_flare(u)   = z0 * exp(R(u) / R_flare) * exp(-R(u)/Rd)
taper_olr(u) = 1.0 / (1.0 + exp((R(u) - R_olr) / dr_olr))
cut_edge(u)  = (1.0 - u**2)

phase_spiral(u, v, t) = m*v - w_0*t + D*log(R_eff(u)/0.15)
rho_arm(u, v, t)      = eps * taper_olr(u) * cos(phase_spiral(u, v, t))

rho(u, v, t)          = exp(-R(u)/Rd) * (1.0 + rho_arm(u, v, t)) * cut_edge(u)

z_m1(u, v, t)         = A_w1 * (u**2) * cos(v - w_p1*t)
z_m2(u, v, t)         = A_w2 * (u**3) * cos(2.0*v - w_p2*t)
z_warp(u, v, t)       = z_m1(u, v, t) + z_m2(u, v, t)

x(u, v)    = R(u) * cos(v)
y(u, v)    = R(u) * sin(v)
z(u, v, t) = Z_flare(u) * (1.0 + 0.12 * rho_arm(u, v, t)) + z_warp(u, v, t)

# ---------------------------------------------------------------------
# 연속 가변 투명도 ARGB 함수 (선명도 보존 원포인트 수정)
# ---------------------------------------------------------------------
norm_r(r) = (r < rho_min) ? 0.0 : ((r > 1.2) ? 1.0 : (r - rho_min)/(1.2 - rho_min))

# [수정] 저밀도 나선팔이 흰 배경에 투명하게 증발하지 않도록 알파 감쇄 보정
get_a(x) = (x <= 0.0) ? 255 : int(200.0 * (1.0 - x)**2)

# 유저 원본 팔레트 수식 100% 유지
get_r(x) = (x < 0.35) ? 0 : ((x < 0.70) ? int(255.0 * (x - 0.35) / 0.35) : 255)
get_g(x) = (x < 0.35) ? int(230.0 * x / 0.35) : ((x < 0.70) ? 255 : int(255.0 * (1.0 - (x - 0.70) / 0.30)))
get_b(x) = (x < 0.35) ? 255 : ((x < 0.70) ? int(255.0 * (1.0 - (x - 0.35) / 0.35)) : 0)

argb_vibrant(r) = \
    (get_a(norm_r(r)) * 16777216) + \
    (get_r(norm_r(r)) * 65536) + \
    (get_g(norm_r(r)) * 256) + \
    get_b(norm_r(r))

set pm3d depthorder transparent
unset colorbox
unset key

# ---------------------------------------------------------------------
# Multiplot 렌더링 루프 (유저 원본 유지)
# ---------------------------------------------------------------------
do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set multiplot layout 1, 2 title sprintf("Advanced Galactic Dynamics (Time t = %.2f / %.2f)", t, t_max) font "Arial,13"
    
    # Left Pane: Top View
    set view equal xyz
    set xrange [-1.8:1.8]; set yrange [-1.8:1.8]; set zrange [-0.8:0.8]; set xyplane at -0.8
    set view 0, 0, 1.1, 1.0
    set title "Top View (Density Wave Arms)"
    splot '++' using (x(u,v)):(y(u,v)):(z(u,v,t)):(argb_vibrant(rho(u,v,t))) with pm3d fc rgb variable notitle
    
    # Right Pane: Side View
    set view 83, 15, 1.1, 1.0
    set title "Side View (Multi-mode S-Warp Precession)"
    splot '++' using (x(u,v)):(y(u,v)):(z(u,v,t)):(argb_vibrant(rho(u,v,t))) with pm3d fc rgb variable notitle
    
    unset multiplot
    set output
}