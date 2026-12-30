"""Replay a 20 Hz camera-only rollout. Pose and gates are scoring overlays."""
import cv2

from .video import GOLD, LAP_COLOURS, MINT, MUTED, WHITE, Video, label, point


class RacingVideo(Video):
    # Video writes alternate control ticks, yielding 2x playback.
    fps = 20
    rgb_heading = 'MuJoCo  /  ARS  /  CAMERA ONLY  /  2x'
    map_heading = 'TRAJECTORY    /    REPLAY ONLY'
    margin_heading = 'MIN LANE MARGIN'

    def _advance(self, row):
        """A paint overlap affects the trace colour but does not invalidate a split."""
        self.minimum = min(self.minimum, row['margin_m'])
        x, y = point(row['x'], row['y'])
        pixel = x-28, y-116
        if self.previous is not None and self.previous != pixel:
            colour = LAP_COLOURS[(len(self.crossings)-1) % 2] if self.crossings else MUTED
            if row['margin_m'] <= 0:
                colour = GOLD
            cv2.line(self.map, self.previous, pixel, colour, 3, cv2.LINE_AA)
        self.previous = pixel

        complete = row.get('complete', False)
        if row['gate'] == 1 + 4*len(self.crossings) and (len(self.crossings) < self.laps or complete):
            self.crossings.append(row['t'])
        # Force either terminal frame through decimation and hold it for 1 s.
        return complete or bool(row.get('terminal'))

    def _clocks(self, frame, row, done, current):
        complete = row.get('complete', False)
        if not complete and row['gate'] > 4*self.laps:
            row = dict(row, gate=4*self.laps)
        super()._clocks(frame, row, complete, current)

    def _map_details(self, frame, row):
        margin = row['margin_m'] * 1000
        status, colour = ('LINE OVERLAP', GOLD) if margin <= 0 else ('ON TRACK', MINT)
        if row.get('complete'):
            status, colour = 'COMPLETE', MINT
        elif row.get('terminal'):
            reason = row['terminal']
            status = reason.replace('_', ' ').upper() if isinstance(reason, str) else 'STOPPED'
            colour = GOLD
        cv2.rectangle(frame, (159, 249), (585, 439), (18, 31, 45), -1)
        label(frame, (183, 284), status, .66, colour, 2)
        label(frame, (183, 320), f'SEED  {self.domain.seed}', .5, MUTED)
        label(frame, (374, 320), f'FRICTION  {self.domain.friction:.2f}', .5, MUTED)
        cv2.line(frame, (183, 339), (560, 339), (53, 73, 93))
        label(frame, (183, 372), 'LANE MARGIN', .5, MUTED)
        label(frame, (183, 414), f'{margin:+.1f} mm', .80, GOLD if margin <= 0 else WHITE, 2)
        if row.get('target_mps') is not None:
            label(frame, (374, 372), 'TARGET SPEED', .5, MUTED)
            label(frame, (374, 414), f"{row['target_mps']:.2f} m/s", .80, WHITE, 2)
