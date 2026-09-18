set terminal pngcairo size 1800, 600 font "Arial,11" background "#05050a"

dt = t_max / total_frames

# ---------------------------------------------------------------------
# 투명도 및 Vibrant 발광 색상 맵핑
# ---------------------------------------------------------------------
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

unset colorbox
unset key
unset grid

# 어두운 배경용 테두리 및 눈금 색상
set border lc rgb "#444455"
set tics tc rgb "#888899"

# ---------------------------------------------------------------------
# 데이터블록 렌더링 루프
# ---------------------------------------------------------------------
do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    # set print $P 호출 시 $P는 자동으로 초기화됨
    set print $P
    do for [np=1:num_particles] {
        r_particle = -Rd * (log(1.0 - 0.99*rand(0)) + log(1.0 - 0.99*rand(0)))
        v_val      = 2.0 * pi * rand(0)
        dz_val     = (rand(0) + rand(0) + rand(0) - 1.5) * 1.5
        u_norm     = r_particle / 1.8
        
        x_p = r_particle * cos(v_val)
        y_p = r_particle * sin(v_val)
        
        H_bulge = 0.15 * exp(-((u_norm/0.18)**2))
        H_disk  = z0 * exp(-r_particle/Rd) + 0.010 * exp(r_particle/R_flare)
        H_sc    = H_bulge + H_disk
        
        phase_sp = m*v_val - w_0*t + D*log((r_particle + 0.01)/0.15)
        rho_arm  = (eps * 1.3) * exp(-r_particle/1.5) * cos(phase_sp)
        
        z_m1   = A_w1 * (u_norm**2) * cos(v_val - w_p1*t)
        z_warp = z_m1 + A_w2 * (u_norm**3) * cos(2.0*v_val - w_p2*t)
        
        z_p   = z_warp + dz_val * H_sc
        rho_p = exp(-r_particle/Rd) * (1.0 + rho_arm) * exp(-1.8 * (dz_val**2))
        
        c_a = get_a(rho_p)
        c_r = get_r(norm_r(rho_p))
        c_g = get_g(norm_r(rho_p))
        c_b = get_b(norm_r(rho_p))
        
        print sprintf("%.4f %.4f %.4f 0x%02X%02X%02X%02X", x_p, y_p, z_p, c_a, c_r, c_g, c_b)
    }
    set print
    
    set multiplot layout 1, 3 title sprintf("3D Monte Carlo Galaxy (Time t = %.2f / %.2f)", t, t_max) font "Arial,13" textcolor rgb "#ffffff"
    
    # Top View
    set size ratio 1.0
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 0, 0, 1.1, 1.0
    set title "Top View" textcolor rgb "#ffffff"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    # Edge-On Side View
    set size ratio (z_lim / xy_lim)
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 90, 0, 1.1, 1.0
    set title "Edge-On Side View" textcolor rgb "#ffffff"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    # 3D Perspective View
    set size ratio 0.8
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 55, 40, 1.1, 1.0
    set title "3D Perspective View" textcolor rgb "#ffffff"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    unset multiplot
    set output
}