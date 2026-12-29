"""Save live ROS image sequences at their original resolution with per-frame timing."""
import argparse
from queue import Full, Queue
import shutil
import sys
from threading import Thread

from .common import camera_args, json_file, make_run, subscribe, write_csv

if __name__ == '__main__' and not {'--help', '-h'}.intersection(sys.argv):
    from src.checks.ros_env import ensure_ros
    ensure_ros(module='src.measure.capture')

import cv2
from src.debug.sensors import decode_image


class Recorder:
    def __init__(self, root, every, capacity=16):
        self.directory = root / 'frames'
        self.directory.mkdir()
        self.every = every
        self.camera_info = None
        self.info_changed = False
        self.rows = []
        self.jobs = Queue(capacity)
        self.error = None
        self.worker = Thread(target=self.write_images, daemon=True)
        self.worker.start()

    def info(self, msg):
        data = dict(width=msg.width, height=msg.height, k=list(map(float, msg.k)),
                    d=list(map(float, msg.d)), distortion_model=msg.distortion_model,
                    frame_id=msg.header.frame_id, binning_x=msg.binning_x, binning_y=msg.binning_y,
                    roi=dict(x_offset=msg.roi.x_offset, y_offset=msg.roi.y_offset,
                             width=msg.roi.width, height=msg.roi.height))
        if self.camera_info is not None and data != self.camera_info:
            self.info_changed = True
        self.camera_info = data

    def receive(self, msg, rx, ros, stamp):
        seq = len(self.rows)
        row = dict(seq=seq, rx_ns=rx, ros_ns=ros, header_ns=stamp,
                   width=msg.width, height=msg.height, encoding=msg.encoding,
                   frame_id=getattr(getattr(msg, 'header', None), 'frame_id', ''),
                   status='sampled_out', file='')
        self.rows.append(row)
        if self.error:
            raise RuntimeError(self.error)
        if seq % self.every:
            return
        try:
            # Keep the ROS message alive until its buffer has been encoded.
            self.jobs.put_nowait((msg, row))
        except Full:
            row['status'] = 'queue_full'

    def write_images(self):
        while True:
            job = self.jobs.get()
            if job is None:
                return
            msg, row = job
            if self.error:
                row['status'] = 'aborted'
                continue
            try:
                if shutil.disk_usage(self.directory).free < 256*1024**2:
                    raise OSError('저장 공간 256 MiB 미만')
                frame = decode_image(msg)
                name = f"{row['seq']:07}.png"
                ok, png = cv2.imencode('.png', frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
                if not ok:
                    raise OSError('PNG encoding failed')
                png.tofile(self.directory/name)
                row.update(file='frames/'+name, status='saved')
            except Exception as exc:
                row['status'] = 'error'
                self.error = str(exc) or type(exc).__name__

    def close(self):
        self.jobs.put(None)
        self.worker.join()
        write_csv(self.directory.parent/'frames.csv', self.rows)
        if self.camera_info is not None and not self.info_changed:
            json_file(self.directory.parent/'camera_info.json', self.camera_info)
        else:
            print('CameraInfo 미수신 또는 기록 도중 값 변경 · 직선 기반 점검 사용')
        counts = {s: sum(r['status'] == s for r in self.rows)
                  for s in ('saved', 'sampled_out', 'queue_full', 'error', 'aborted')}
        json_file(self.directory.parent/'capture.json',
                  dict(received=len(self.rows), every=self.every, **counts, error_message=self.error))
        print(counts)
        if self.error or not counts['saved']:
            raise RuntimeError(self.error or '저장 영상 없음 · 토픽과 도메인을 확인하세요.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    camera_args(p)
    p.add_argument('--info-topic', default='/camera/camera_info')
    p.add_argument('--scan-topic', default='/scan')
    p.add_argument('--scan', action='store_true', help='같은 Jetson의 라이다도 저장')
    p.add_argument('--every', type=int, default=1, help='수신 N장마다 한 장 저장')
    args = p.parse_args()
    if args.every < 1 or not 1 <= args.seconds <= 3600:
        p.error('every >= 1, seconds 1..3600')
    root = make_run(args.out, 'camera')
    json_file(root/'source.json', dict(topic=args.topic, domain_id=args.domain_id,
              info_topic=args.info_topic, scan_topic=args.scan_topic if args.scan else None))
    from .scans import ScanLog
    scans = ScanLog(root) if args.scan else None
    recorder = Recorder(root, args.every)
    try:
        subscribe(args, recorder.receive, info=recorder.info, scan=scans.receive if scans else None)
    finally:
        try:
            recorder.close()
        finally:
            if scans:
                scans.close()


if __name__ == '__main__':
    main()
