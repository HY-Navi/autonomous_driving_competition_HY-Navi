"""Regenerate link-local, metre-scale STL visuals from the supplied ORDA STEP."""
from math import pi
from pathlib import Path

from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.collections import Sequence_TDF_Label
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDataStd import TDataStd_Name
from OCP.TDF import TDF_Label
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool

HERE = Path(__file__).resolve().parent
STEP = HERE.parents[1] / "하드웨어" / "orda_car.step"


def read_parts():
    reader = STEPCAFControl_Reader()
    doc = TDocStd_Document(TCollection_ExtendedString("XCAF"))
    if reader.ReadFile(str(STEP)) != IFSelect_RetDone or not reader.Transfer(doc):
        raise ValueError(f"Cannot read {STEP}")
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    roots, components = Sequence_TDF_Label(), Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    if roots.Length() != 1 or not tool.GetComponents_s(roots.Value(1), components):
        raise ValueError("Expected one STEP assembly")
    parts = {}
    for i in range(1, components.Length() + 1):
        component = components.Value(i)
        ref, name = TDF_Label(), TDataStd_Name()
        tool.GetReferredShape_s(component, ref)
        if not ref.FindAttribute(TDataStd_Name.GetID_s(), name):
            raise ValueError(f"Missing name for component {i}")
        parts[name.Get().ToExtString()] = tool.GetShape_s(component)
    return parts


def export(shape, name, origin_mm=(135, 0, 40), axis=(0, 0, 1), angle=0):
    # Convert each CAD point p to R^-1 (p - link_origin) in metres.
    pose = gp_Trsf()
    pose.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(*axis)), angle)
    pose.SetTranslationPart(gp_Vec(*origin_mm))
    convert = gp_Trsf()
    convert.SetScale(gp_Pnt(), 0.001)
    convert.Multiply(pose.Inverted())
    local = BRepBuilderAPI_Transform(shape, convert, True).Shape()
    BRepMesh_IncrementalMesh(local, 0.00015, False, 0.32, False)
    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    path = HERE / "meshes" / f"{name}.stl"
    if not writer.Write(local, str(path)):
        raise OSError(f"Cannot write {path}")


if __name__ == "__main__":
    parts = read_parts()
    (HERE / "meshes").mkdir(exist_ok=True)
    for part in ("cab", "side_skirt_left", "side_skirt_right", "chassis", "axles",
                 "board", "arduino_mega", "jetson", "cover_plate", "camera_mount"):
        export(parts[part], part)
    # All six tires have identical geometry. The right side faces the other way.
    export(parts["wheel_front_left"], "wheel", (270, 85, 40))
    export(parts["camera"], "camera", (387.24478940414, 0, 230), (0, 1, 0), 0.184729565)
    export(parts["lidar"], "lidar", (280, 0, 260), angle=pi)
