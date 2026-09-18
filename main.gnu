# =====================================================================
# Dual-View Full Cycle S-Shape Warp & Precession Simulation
# =====================================================================

set terminal pngcairo size 1600, 800 font "Arial,11"

set parametric
set dummy u, v

set urange [0.001:pi-0.001]
set vrange [0:2*pi]

set samples 140, 140
set isosamples 140, 140

# 1. 은하 기본 파라미터
Rmax    = 1.6
Rd      = 0.55
z0      = 0.08
eps     = 0.75
m       = 2
D       = 3.2
rho_min = 0.04

# ---------------------------------------------------------------------
# [주기 동기화 물리 파라미터]
# - w_p = 0.20 -> 세차 1주기 T_p = 10*pi (~31.42)
# - w_0 = 0.80 -> 자전 1주기 T_r = 2.5*pi (~7.85) (1 세차주기당 4 자전)
# ---------------------------------------------------------------------
w_0     = 0.80     # 자전 속도
w_p     = 0.20     # 세차운동 속도
A_w     = 0.28     # S자 휨 높이

# 2. 물리 수식 정의
R(u)       = Rmax * sin(u)
Z_shape(u) = z0 * cos(u) * exp(-R(u)/Rd)
R_eff(u)   = R(u) + 0.01

phase_spiral(u, v, t) = m*v - w_0*t + D*log(R_eff(u)/0.15)
rho_raw(u, v, t)      = exp(-R(u)/Rd) * (1.0 + eps * cos(phase_spiral(u, v, t)))
rho(u, v, t)          = (rho_raw(u, v, t) < rho_min) ? 1/0 : rho_raw(u, v, t)

phase_warp(v, t)      = v - w_p * t
z_warp(u, v, t)       = A_w * ((R(u)/Rmax)**2) * cos(phase_warp(v, t))

x(u, v)    = R(u) * cos(v)
y(u, v)    = R(u) * sin(v)
z(u, v, t) = (rho_raw(u, v, t) < rho_min) ? 1/0 : Z_shape(u) * (1.0 + 0.15 * cos(phase_spiral(u, v, t))) + z_warp(u, v, t)

# Palette 및 스타일 설정
set cbrange [rho_min:1.2]
set palette defined ( \
    rho_min "white",      \
    0.20    "light-cyan", \
    0.40    "blue",       \
    0.65    "yellow",     \
    0.90    "red",        \
    1.20    "dark-red"    \
)

set pm3d depthorder transparent
set style fill transparent solid 0.50 noborder
unset key

# ---------------------------------------------------------------------
# 3. 풀 스케일 1주기 선 계산 루프 (250 프레임, t_max = 10 * pi)
# ---------------------------------------------------------------------
total_frames = 250
t_max        = 10.0 * pi   # 약 31.4159 (완전한 1 세차주기 + 4 자전주기)
dt           = t_max / total_frames

print "--------------------------------------------------"
print " Rendering Full 1-Cycle Precession Frames (250 frames)..."
print "--------------------------------------------------"

do for [i=0:total_frames] {
    t = i * dt
    
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set multiplot layout 1, 2 title sprintf("Galactic S-Shape Warp & Precession [Full Cycle] (Time t = %.2f / %.2f)", t, t_max) font "Arial,14"
    
    # Left Pane: Top View (Face-on)
    set view equal xyz
    set xrange [-1.8:1.8]
    set yrange [-1.8:1.8]
    set zrange [-0.7:0.7]
    set xyplane at -0.7
    set view 0, 0, 1.1, 1.0
    set title "Top View (Spiral Arms Rotation)"
    
    splot '++' using (x(u,v)):(y(u,v)):(z(u,v,t)):(rho(u,v,t)) with pm3d
    
    # Right Pane: Side View (Edge-on)
    set view 83, 15, 1.1, 1.0
    set title "Side View (Complete S-Warp Precession Wobble)"
    
    splot '++' using (x(u,v)):(y(u,v)):(z(u,v,t)):(rho(u,v,t)) with pm3d
    
    unset multiplot
    
    if (i % 25 == 0 || i == total_frames) {
        progress = (i * 100) / total_frames
        print sprintf(" Progress: [%3d%%] (%d/%d frames rendered)", progress, i, total_frames)
    }
}

set output
print "--------------------------------------------------"
print " Rendering Complete! 250 frames saved to 'output/' folder."
print "--------------------------------------------------"