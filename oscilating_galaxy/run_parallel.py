import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

os.chdir(os.path.dirname(os.path.abspath(__file__)))

with open('config.json', 'r', encoding='utf-8') as f:
    config = json.load(f)

# physics 파라미터 및 t_max, total_frames 전역 인자 결합
physics_args = '; '.join([f'{k}={v}' for k, v in config['physics'].items()])
global_args = f"t_max={config['t_max']}; total_frames={config['total_frames']}"
base_gnu_args = f"{physics_args}; {global_args}"


def clean_output():
    if os.path.exists('output'):
        for file in os.listdir('output'):
            if file.endswith('.png'):
                try:
                    os.remove(os.path.join('output', file))
                except Exception:
                    pass
    else:
        os.makedirs('output', exist_ok=True)


def render_single_frame(frame_idx):
    gnu_cmd_args = f'{base_gnu_args}; s_frame={frame_idx}; e_frame={frame_idx}'
    cmd = f'gnuplot -e "{gnu_cmd_args}" render_parallel.gnu'
    subprocess.run(
        cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    return frame_idx


if __name__ == '__main__':
    clean_output()

    print('📸 [1/3] 미리보기 프레임(Frame 0) 렌더링 중...')
    render_single_frame(0)

    preview_src = 'output/warp_frame_000.png'
    preview_dst = 'preview.png'
    if os.path.exists(preview_src):
        shutil.copy(preview_src, preview_dst)
        print(f'✅ 미리보기 생성 완료: {os.path.abspath(preview_dst)}')

    user_input = (
        input('\n[2/3] 미리보기를 확인했습니다. 전체 렌더링을 진행할까요? (y/n): ')
        .strip()
        .lower()
    )

    if user_input == 'y':
        clean_output()  # 렌더링 시작 직전 0번 및 잔여 이미지 완전 삭제
        total_frames = config['total_frames']
        num_cores = os.cpu_count() or 4

        print(
            f'\n🚀 [3/3] [{num_cores} 코어] 전체 렌더링 시작 (총 {total_frames} 프레임)...'
        )
        start_time = time.time()

        completed = 0
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_cores
        ) as executor:
            futures = [
                executor.submit(render_single_frame, i) for i in range(total_frames)
            ]

            for future in concurrent.futures.as_completed(futures):
                completed += 1
                percent = (completed / total_frames) * 100
                bar = '█' * int(30 * completed // total_frames) + '░' * (
                    30 - int(30 * completed // total_frames)
                )
                sys.stdout.write(
                    f'\rProgress: [{bar}] {percent:5.1f}% ({completed}/{total_frames})'
                )
                sys.stdout.flush()

        render_time = time.time() - start_time
        print(f'\n렌더링 완료! ({render_time:.2f}초)')

        output_mp4 = config['output_mp4']
        fps = config['fps']
        ffmpeg_cmd = (
            f'ffmpeg -y -framerate {fps} -i output/warp_frame_%03d.png -c:v libx264'
            f' -pix_fmt yuv420p {output_mp4}'
        )

        subprocess.run(
            ffmpeg_cmd,
            shell=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(
            f'🎉 모든 작업 완료: {output_mp4} (총 소요 시간: {time.time()-start_time:.2f}초)'
        )
    else:
        print('❌ 전체 렌더링이 취소되었습니다.')