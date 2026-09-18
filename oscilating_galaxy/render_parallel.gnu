set terminal pngcairo size 1800, 600 font "Arial,11" background "#05050a"

dt = t_max / total_frames

norm_r(r) = (r <= 0.0) ? 0.0 : ((r >= 1.0) ? 1.0 : r**0.5)

get_a(x)  = int(248.0 - 158.0 * (norm_r(x)**0.6))

get_r(x)  = (x < 0.25) ? int(110.0 + 50.0 * (x/0.25)) : \
            ((x < 0.50) ? int(160.0 + 95.0 * ((x-0.25)/0.25)) : 255)

get_g(x)  = (x < 0.25) ? int(180.0 + 45.0 * (x/0.25)) : \
            ((x < 0.50) ? 225 : \
            ((x < 0.75) ? int(225.0 - 110.0 * ((x-0.50)/0.25)) : \
            int(115.0 - 25.0 * ((x-0.75)/0.25))))

get_b(x)  = (x < 0.25) ? 255 : \
            ((x < 0.50) ? 255 : \
            ((x < 0.75) ? int(110.0 - 20.0 * ((x-0.50)/0.25)) : \
            int(90.0 - 20.0 * ((x-0.75)/0.25))))

# -------------------------------------------------------------
# 공명 반경 및 막대 매개변수 연산 (독립변수 연동)
# -------------------------------------------------------------
R_cr  = V_rot / w_0                       # 공교점 반경
R_bar = 0.85 * R_cr                       # 막대 장축 반경
b_bar = q_bar * R_bar                     # 막대 단축 반경
R_olr = (1.0 + 1.0 / sqrt(2.0)) * R_cr    # Outer Lindblad Resonance

unset colorbox
unset key
unset grid

set border lc rgb "#444455"
set tics tc rgb "#888899"

do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set print $P
    do for [np=1:num_particles] {
        r_particle = -Rd * (log(1.0 - 0.99*rand(0)) + log(1.0 - 0.99*rand(0)))
        v_val      = 2.0 * pi * rand(0)
        
        # 1. 위치 좌표 (관측 정지 좌표계)
        x_p = r_particle * cos(v_val)
        y_p = r_particle * sin(v_val)
        
        # 2. 막대 회전 좌표계
        theta_bar = v_val - w_0 * t
        x_b = r_particle * cos(theta_bar)
        y_b = r_particle * sin(theta_bar)
        
        # 3. Super-Gaussian 막대 밀도
        r_bar_ellip = sqrt((x_b / R_bar)**2 + (y_b / b_bar)**2)
        rho_bar     = eps_bar * exp(-r_bar_ellip**n_bar)
        
        # 4. 나선팔 연산
        phase_rot = (r_particle > R_bar) ? (D * log(r_particle / R_bar)) : 0.0
        phase_sp  = m * theta_bar + phase_rot
        arm_decay  = R_olr - R_bar
        arm_weight = (r_particle > R_bar) ? exp(-(r_particle - R_bar) / arm_decay) : 0.0
        rho_arm    = (eps * 1.5) * arm_weight * cos(phase_sp)
        
        # 5. 수직 구조 (완만한 Bulge + Disk + Warp)
        dz_val  = (rand(0) + rand(0) + rand(0) - 1.5) * 1.15
        u_norm  = r_particle / 1.8
        
        # H_bulge 반경 감쇄 스케일을 0.35로 확장하여 마름모 가시화 방지
        H_bulge = 0.12 * exp(-r_particle / 0.35)
        H_disk  = z0 * exp(-r_particle / Rd) + 0.010 * exp(r_particle / R_flare)
        H_sc    = H_bulge + H_disk
        
        z_m1   = A_w1 * (u_norm**2) * cos(v_val - w_p1*t)
        z_warp = z_m1 + A_w2 * (u_norm**3) * cos(2.0*v_val - w_p2*t)
        
        z_p = z_warp + dz_val * H_sc
        
        # 밀도 합성
        rho_p = exp(-r_particle / Rd) * (1.0 + rho_bar + rho_arm) * exp(-1.8 * (dz_val**2))
        
        c_a = get_a(rho_p)
        c_r = get_r(norm_r(rho_p))
        c_g = get_g(norm_r(rho_p))
        c_b = get_b(norm_r(rho_p))
        
        print sprintf("%.4f %.4f %.4f 0x%02X%02X%02X%02X", x_p, y_p, z_p, c_a, c_r, c_g, c_b)
    }
    set print
    
    set multiplot title sprintf("3D Monte Carlo Barred Galaxy (t = %.2f)", t) font "Arial,13" textcolor rgb "#ffffff"
    
    # --- Top View (Panel 1) ---
    set origin 0.01, 0.05
    set size 0.31, 0.88
    set size ratio 1.0
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 0, 0, 1.1, 1.0
    set title "Top View" textcolor rgb "#ffffff"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    # --- Edge-On Side View (Panel 2) ---
    set origin 0.34, 0.05
    set size 0.31, 0.88
    set size ratio (z_lim / xy_lim)
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 90, 0, 1.1, 1.0
    set title "Edge-On Side View" textcolor rgb "#ffffff"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    # --- 3D Perspective View (Panel 3) ---
    set origin 0.67, 0.05
    set size 0.31, 0.88
    set size ratio 0.8
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 55, 40, 1.1, 1.0
    set title "3D Perspective View" textcolor rgb "#ffffff"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    unset multiplot
    set output
}