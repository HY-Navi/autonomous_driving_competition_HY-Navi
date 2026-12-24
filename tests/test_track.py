"""Check shipped assets against the requested physical dimensions, independent of ROS."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

from sim.track.build import markings

TRACK = Path(__file__).resolve().parents[1] / 'sim' / 'track'


def vertices(color):
    lines = (TRACK / f'{color}.obj').read_text().splitlines()
    return [(float(x), float(y)) for x, y, z in
            (line.split()[1:] for line in lines if line.startswith('v '))]


def cross_section(points, x):
    """Collect straight strip bounds along a vertical cut away from corners."""
    intervals = []
    for i in range(0, len(points), 4):
        xs, ys = zip(*points[i:i+4])
        if min(xs) < x < max(xs):
            intervals.append((min(ys), max(ys)))
    return sorted(intervals)


class TrackTest(unittest.TestCase):
    def test_flat_ground_and_resources(self):
        tree = ET.parse(TRACK / 'track.urdf')
        floor, = tree.findall('.//collision')
        self.assertEqual(list(map(float, floor.find('geometry/box').get('size').split())),
                         [8.60, 5.92, .02])
        self.assertEqual(float(floor.find('origin').get('xyz').split()[-1]), -.01)
        for mesh in tree.findall('.//mesh'):
            self.assertTrue((TRACK / mesh.get('filename')).is_file())
        self.assertTrue((TRACK / 'infield.mtl').is_file())

    def test_print_is_optional(self):
        from sim.static import add_static
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'track.urdf'
            path.write_bytes((TRACK / 'track.urdf').read_bytes())
            root = ET.fromstring('<mujoco><asset/><worldbody/></mujoco>')
            add_static(root, path)
            self.assertIsNone(root.find(".//geom[@name='infield_print']"))
            self.assertIsNotNone(root.find(".//geom[@name='white_lines_and_checker']"))

    def test_shipped_meshes_match_generator(self):
        with tempfile.TemporaryDirectory() as td:
            for name, paint in zip(('white.obj', 'yellow.obj'), markings()):
                path = Path(td) / name
                paint.write(path)
                self.assertEqual(path.read_bytes(), (TRACK / name).read_bytes())
                for i, j, k in paint.faces:
                    a, b, c = [paint.vertices[index - 1] for index in (i, j, k)]
                    normal = (b[0]-a[0]) * (c[1]-a[1]) - (b[1]-a[1]) * (c[0]-a[0])
                    self.assertGreater(normal, 0)

    def test_outer_edge_and_cross_sections(self):
        white, yellow = vertices('white'), vertices('yellow')
        self.assertEqual((min(x for x, _ in white), max(x for x, _ in white)), (-3.59, 3.59))
        # 4.18 m between top and bottom of the regular loop, +0.14 m passing lane.
        self.assertEqual(max(y for _, y in white), 2.26)
        self.assertEqual(min(y for _, y in yellow), -1.92)
        self.assertEqual(min(y for _, y in white), -2.06)
        self.assertEqual(cross_section(white, .02),
                         [(-2.06, -2.045), (-1.78, -1.765), (2.105, 2.12), (2.245, 2.26)])
        self.assertEqual(cross_section(yellow, .02), [(-1.92, -1.905)])
        self.assertEqual(cross_section(yellow, .12), [])
        self.assertEqual(cross_section(white, .12), cross_section(white, .02))
        self.assertEqual(len(yellow), 21 * 4)

    def test_checker_and_control_lines(self):
        white = vertices('white')
        self.assertEqual(len(cross_section(white, -1.025)), 4 + 4)
        self.assertEqual(len(cross_section(white, -.975)), 4 + 3)
        self.assertIn((2.12, 2.245), cross_section(white, -.341))
        self.assertIn((.1625, .1775), cross_section(white, 3.5))
