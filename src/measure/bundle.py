"""Build a portable kit without ROS binaries, local credentials or recordings."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


ROOT = Path(__file__).resolve().parents[2]


def main():
    target = ROOT/'data/hy-measure.zip'
    target.parent.mkdir(parents=True, exist_ok=True)
    groups = {
        'src/measure': '__init__ common capture preview latency motor intrinsics gates odometry scans motion',
        'src/checks': 'check_sensor check_vehicle check_wheel ros_env runtime single_sensor.launch view_sensors vnc_display',
        'src/debug': 'sensors sensor_metrics sensor_view',
        'sim': '__init__',
        'sim/rl': '__init__ course policy adaptive vision',
        'sim/track': 'build',
        'tests': 'test_measure_live test_measure_intrinsics test_measure_gates test_measure_odometry test_measure_motion',
    }
    files = [f'{folder}/{stem}.py' for folder, stems in groups.items() for stem in stems.split()]
    files.extend(['src/debug/timeline.html', 'sim/rl/policy_stress.json', 'sim/rl/policy_surface.json',
                  'src/checks/README.md', 'docs/01-first-drive.md', 'docs/06-field-measurement.md',
                  'docs/measure-intrinsics.md', 'docs/measure-gates.md', 'docs/measure-odometry.md', 'sim/vehicle/orda_car.urdf'])
    with ZipFile(target, 'w', compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(ROOT / file, file)
        archive.write(ROOT/'results/rl/surface/train/final.json', 'sim/rl/policy_surface_final.json')
    with ZipFile(target) as archive:
        if archive.testzip() is not None:
            raise OSError('ZIP integrity error')
    print(target)


if __name__ == '__main__':
    main()
