import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import time

# 작업 디렉토리를 현재 파일 위치로 고정
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. Config 파일 로드
with open('config.json', 'r', encoding='utf-8') as f:
  config = json.load(f)

physics_args = '; '.join(
    [f'{k}={v}' for k, v in config['physics'].items()]
)


def render_single_frame(frame_idx):
  gnu_cmd_args = f'{physics_args}; s_frame={frame_idx}; e_frame={frame_idx}'
  cmd = f'gnuplot -e "{gnu_cmd_args}" render_parallel.gnu'
  subprocess.run(
      cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
  )
  return frame_idx


if __name__ == '__main__':
  # [수정] 메인 프로세스에서만 렌더링 전 output 폴더 완전 초기화
  if os.path.exists('output'):
    shutil.rmtree('output')
  os.makedirs('output', exist_ok=True)

  total_frames = config['total_frames']
  num_cores = os.cpu_count() or 4
  total_tasks = total_frames + 1

  print(
      f'[{num_cores} 코어] config.json 파라미터 적용 렌더링 시작'
      f' (총 {total_tasks} 프레임)...'
  )
  start_time = time.time()

  completed = 0
  with concurrent.futures.ProcessPoolExecutor(
      max_workers=num_cores
  ) as executor:
    futures = [
        executor.submit(render_single_frame, i) for i in range(total_tasks)
    ]

    for future in concurrent.futures.as_completed(futures):
      completed += 1
      percent = (completed / total_tasks) * 100
      bar = '█' * int(30 * completed // total_tasks) + '░' * (
          30 - int(30 * completed // total_tasks)
      )
      sys.stdout.write(
          f'\rProgress: [{bar}] {percent:5.1f}% ({completed}/{total_tasks})'
      )
      sys.stdout.flush()

  render_time = time.time() - start_time
  print(f'\n렌더링 완료! ({render_time:.2f}초)')

  # FFmpeg 합성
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
      f'모든 작업 완료: {output_mp4} (총 소요 시간: {time.time()-start_time:.2f}초)'
  )