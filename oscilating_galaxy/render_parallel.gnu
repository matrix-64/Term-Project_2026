set terminal pngcairo size 1800, 600 font "Arial,11" background "#05050a"

dt = t_max / total_frames

# -------------------------------------------------------------
# Z축 스케일 및 물리 매개변수 Config 기본값 세팅
# -------------------------------------------------------------
if (!exists("z_lim"))   z_lim = 0.5
if (!exists("z0"))      z0 = 0.08
if (!exists("R_flare")) R_flare = 1.2

# -------------------------------------------------------------
# 공명 반경 및 물리 매개변수 연산
# -------------------------------------------------------------
R_cr  = V_rot / w_0
R_bar = 0.85 * R_cr
b_bar = q_bar * R_bar
R_olr = (1.0 + 1.0 / sqrt(2.0)) * R_cr

# -------------------------------------------------------------
# [통합 3차원 공간 밀도장 rho_3D(x, y, z, t)]
# -------------------------------------------------------------
r_xy(x, y) = sqrt(x**2 + y**2)

# 회전 좌표계
x_b(x, y, t) = x * cos(w_0 * t) + y * sin(w_0 * t)
y_b(x, y, t) = -x * sin(w_0 * t) + y * cos(w_0 * t)
theta_b(x, y, t) = atan2(y_b(x, y, t), x_b(x, y, t))

# 1. 3D Warp 곡면 z_w(x, y, t)
u_norm(x, y) = r_xy(x, y) / xy_lim
smooth_ramp(r) = 1.0 - exp(-(r / R_bar)**2)
z_w(x, y, t) = (A_w1 * (u_norm(x,y)**2) * cos(theta_b(x,y,t) - w_p1*t) + A_w2 * (u_norm(x,y)**3) * cos(2.0*theta_b(x,y,t) - w_p2*t)) * smooth_ramp(r_xy(x,y))

# 2. Plummer Bulge & Bar/Arm 2D 표면 밀도
a_b = 0.20 * R_bar
rho_b0 = eps_bar * 1.4
q_b = 0.70  # Bulge 편평도

Sigma_bulge(r) = (2.0 * a_b * rho_b0 * q_b / 3.0) / ((1.0 + (r/a_b)**2)**2)

phase_rot(r)     = D * log(1.0 + r / R_bar) * smooth_ramp(r)
arm_decay(r)     = exp(-((r - R_bar) / (R_olr - R_bar))**2)
r_bar_ellip(x, y, t) = sqrt((x_b(x,y,t) / R_bar)**2 + (y_b(x,y,t) / b_bar)**2)

rho_bar_val(x, y, t) = eps_bar * exp(-r_bar_ellip(x,y,t)**n_bar)
rho_arm_val(x, y, t) = eps * arm_decay(r_xy(x,y)) * cos(m * theta_b(x,y,t) + phase_rot(r_xy(x,y))) * smooth_ramp(r_xy(x,y))

Sigma_disk(x, y, t)  = exp(-r_xy(x,y)/Rd) * (1.0 + rho_bar_val(x,y,t) + rho_arm_val(x,y,t))
proj_top(x, y, t)     = Sigma_bulge(r_xy(x,y)) + Sigma_disk(x, y, t)

# 3. 3D Side View (Y-Integral) 수직 스케일 함수
H_scale(x, y) = z0 * (1.0 + 0.15 * exp(r_xy(x,y)/R_flare))
sech(u) = (abs(u) > 20.0 ? 0.0 : 2.0 / (exp(u) + exp(-u)))

rho_bulge_3d(x, y, z) = rho_b0 / ((1.0 + (sqrt(x**2 + y**2 + (z/q_b)**2)/a_b)**2)**2.5)
rho_disk_3d(x, y, z, t) = (Sigma_disk(x, y, t) / (2.0 * H_scale(x,y))) * (sech((z - z_w(x,y,t)) / H_scale(x,y))**2)
rho_3d(x, y, z, t) = rho_bulge_3d(x, y, z) + rho_disk_3d(x, y, z, t)

proj_side(x, z, t) = (\
    rho_3d(x, -1.80, z, t) + rho_3d(x, -1.44, z, t) + rho_3d(x, -1.08, z, t) + \
    rho_3d(x, -0.72, z, t) + rho_3d(x, -0.36, z, t) + rho_3d(x,  0.00, z, t) + \
    rho_3d(x,  0.36, z, t) + rho_3d(x,  0.72, z, t) + rho_3d(x,  1.08, z, t) + \
    rho_3d(x,  1.44, z, t) + rho_3d(x,  1.80, z, t) \
) * (3.6 / 11.0)

# -------------------------------------------------------------
# 3D 볼륨 표면 수식 (Side View 물리 모델과 100% 동기화)
# -------------------------------------------------------------
R_taper = 1.85
taper(r) = (r >= R_taper ? 0.0 : (1.0 - (r/R_taper)**2)**2)

# Side View 물리 모델(H_scale, q_b*a_b) 직접 연동 (중심부 뾰족 현상 제거)
k_disk  = 2.2    # sech^2 밀도 임계 범위 배수
k_bulge = 2.0    # Bulge 3D 타원체 높이 배수

h_bulge_3d(r)   = k_bulge * q_b * a_b * exp(-(r / (1.5 * a_b))**2)
h_disk_3d(x, y) = k_disk * H_scale(x, y)

h_eff(x, y, t)  = sqrt(h_bulge_3d(r_xy(x,y))**2 + h_disk_3d(x, y)**2) * taper(r_xy(x,y))

z_top(x, y, t)    = z_w(x, y, t) + h_eff(x, y, t)
z_bottom(x, y, t) = z_w(x, y, t) - h_eff(x, y, t)

# -------------------------------------------------------------
# Palette 및 그래픽 세팅
# -------------------------------------------------------------
set isosamples 80, 80
set palette defined ( \
    0.0 "#05050a", \
    0.15 "#122040", \
    0.35 "#2d70a0", \
    0.60 "#50c8b4", \
    0.82 "#f0d870", \
    1.00 "#ffffff"  \
)

set cbrange [0:1.6]

unset colorbox
unset key
set border lc rgb "#444455"
set tics tc rgb "#888899"

do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set multiplot title sprintf("Barred Galaxy 3D Spatial Density Field (t = %.2f)", t) font "Arial,13" textcolor rgb "#ffffff"
    
    # --- Top View (Panel 1) ---
    set pm3d map interpolate 2,2
    set origin 0.01, 0.05
    set size 0.31, 0.88
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]
    set title "Top View (Z-Integral)" textcolor rgb "#ffffff"
    splot proj_top(x, y, t) with pm3d notitle
    
    # --- Edge-On Side View (Panel 2) ---
    set pm3d map interpolate 2,2
    set origin 0.34, 0.05
    set size 0.31, 0.88
    set xrange [-xy_lim:xy_lim]
    set yrange [-z_lim:z_lim]
    set title "Edge-On Side View (Y-Integral)" textcolor rgb "#ffffff"
    splot proj_side(x, y, t) with pm3d notitle
    
    # --- 3D Volumetric Density (Panel 3) ---
    set pm3d at s depthorder
    set origin 0.67, 0.05
    set size 0.31, 0.88
    set xrange [-xy_lim:xy_lim]
    set yrange [-xy_lim:xy_lim]
    set zrange [-z_lim:z_lim]
    set urange [-xy_lim:xy_lim]
    set vrange [-xy_lim:xy_lim]
    set xyplane at -z_lim
    set view 55, 35, 1.0, 1.0
    set title "3D Volumetric Density" textcolor rgb "#ffffff"
    
    splot '++' using 1:2:\
        (r_xy($1,$2) > R_taper ? 1/0 : z_top($1,$2,t)):\
        (proj_top($1,$2,t)) with pm3d notitle, \
          '++' using 1:2:\
        (r_xy($1,$2) > R_taper ? 1/0 : z_bottom($1,$2,t)):\
        (proj_top($1,$2,t)) with pm3d notitle
    
    unset multiplot
    set output
}