set terminal pngcairo size 1800, 600 font "Arial,11"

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
            ((x < 0.50) ? int(255.0 - 145.0 * ((x-0.25)/0.25)) : \
            ((x < 0.75) ? int(110.0 - 20.0 * ((x-0.50)/0.25)) : \
            int(90.0 - 20.0 * ((x-0.75)/0.25))))

argb_vibrant(r) = \
    (get_a(r) * 16777216) + \
    (get_r(norm_r(r)) * 65536) + \
    (get_g(norm_r(r)) * 256) + \
    get_b(norm_r(r))

unset colorbox
unset key

# ---------------------------------------------------------------------
# 데이터블록 렌더링 루프
# ---------------------------------------------------------------------
do for [i=s_frame:e_frame] {
    t = i * dt
    set output sprintf("output/warp_frame_%03d.png", i)
    
    set print $P
    do for [np=1:num_particles] {
        # Gamma(2) 난수 분포 (중심 극선 쏠림 방지)
        r_val  = -Rd * (log(1.0 - 0.99*rand(0)) + log(1.0 - 0.99*rand(0)))
        v_val  = 2.0 * pi * rand(0)
        dz_val = (rand(0) + rand(0) + rand(0) - 1.5) * 1.5
        u_norm = r_val / 1.8
        
        x_p = r_val * cos(v_val)
        y_p = r_val * sin(v_val)
        
        H_bulge = 0.15 * exp(-((u_norm/0.18)**2))
        H_disk  = z0 * exp(-r_val/Rd) + 0.010 * exp(r_val/R_flare)
        H_sc    = H_bulge + H_disk
        
        phase_sp = m*v_val - w_0*t + D*log((r_val + 0.01)/0.15)
        rho_arm  = (eps * 1.3) * exp(-r_val/1.5) * cos(phase_sp)
        
        z_m1   = A_w1 * (u_norm**2) * cos(v_val - w_p1*t)
        z_warp = z_m1 + A_w2 * (u_norm**3) * cos(2.0*v_val - w_p2*t)
        
        z_p   = z_warp + dz_val * H_sc
        rho_p = exp(-r_val/Rd) * (1.0 + rho_arm) * exp(-1.8 * (dz_val**2))
        
        c_p   = argb_vibrant(rho_p)
        
        print sprintf("%f %f %f %d", x_p, y_p, z_p, c_p)
    }
    set print
    
    set multiplot layout 1, 3 title sprintf("3D Monte Carlo Galaxy (Time t = %.2f / %.2f)", t, t_max) font "Arial,13"
    
    # 1. Top View
    set size ratio 1.0
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 0, 0, 1.1, 1.0
    set title "Top View"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    # 2. Edge-On Side View (Z축 비율 동적 계산)
    set size ratio (z_lim / xy_lim)
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 90, 0, 1.1, 1.0
    set title "Edge-On Side View"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    # 3. 3D Perspective View
    set size ratio 0.8
    set xrange [-xy_lim:xy_lim]; set yrange [-xy_lim:xy_lim]; set zrange [-z_lim:z_lim]; set xyplane at -z_lim
    set view 65, 35, 1.1, 1.0
    set title "3D Perspective View"
    splot $P using 1:2:3:4 with points pt 7 ps 0.15 lc rgb variable notitle
    
    unset multiplot
    set output
}