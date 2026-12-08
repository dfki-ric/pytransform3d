"""Load transformations from URDF files.

See :doc:`user_guide/transform_manager` for more information.
"""

from __future__ import annotations

import os
import re
import warnings
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from lxml import etree

from .rotations import (
    matrix_from_euler,
    matrix_from_axis_angle,
    norm_vector,
)
from .transform_manager import TransformManager
from .transformations import transform_from, concat


if TYPE_CHECKING:  # pragma: no cover
    from collections.abc import Hashable
    from lxml.etree import _Element as Element
    from mpl_toolkits.mplot3d import Axes3D


class UrdfTransformManager(TransformManager):
    """Transformation manager that can load URDF files.

    The Unified Robot Description Format (URDF) [1]_ is the most common format
    to describe kinematic and dynamic properties of robots [2]_. This
    transformation manager allows to set the joint configurations of a robot
    loaded from a URDF file and provides an interface to its geometric and
    visual representation.

    .. warning::

        Note that this module requires the Python package lxml.

    .. note::

        Joint angles must be given in radians.

    Parameters
    ----------
    strict_check : bool, optional (default: True)
        Raise a ValueError if the transformation matrix is not numerically
        close enough to a real transformation matrix. Otherwise we print a
        warning.

    check : bool, optional (default: True)
        Check if transformation matrices are valid and requested nodes exist,
        which might significantly slow down some operations.

    References
    ----------
    .. [1] ROS Wiki: urdf, http://wiki.ros.org/urdf

    .. [2] Tola, D., Corke, P. (2023). Understanding URDF: A Dataset and
       Analysis. In IEEE Robotics and Automation Letters 9(5), pp. 4479-4486,
       doi: 10.1109/LRA.2024.3381482. https://arxiv.org/abs/2308.00514
    """

    _joints: dict[
        str,
        tuple[
            Hashable, Hashable, np.ndarray, np.ndarray, tuple[float, float], str
        ],
    ]
    collision_objects: list[Geometry]
    visuals: list[Geometry]

    def __init__(self, strict_check: bool = True, check: bool = True):
        super().__init__(strict_check, check)
        self._joints = {}
        self.collision_objects = []
        self.visuals = []

    def add_joint(
        self,
        joint_name: str,
        from_frame: Hashable,
        to_frame: Hashable,
        child2parent: npt.ArrayLike,
        axis: npt.ArrayLike,
        limits: tuple[float, float] = (float("-inf"), float("inf")),
        joint_type: str = "revolute",
    ):
        """Add joint.

        Parameters
        ----------
        joint_name : str
            Name of the joint

        from_frame : Hashable
            Child link of the joint

        to_frame : Hashable
            Parent link of the joint

        child2parent : array-like, shape (4, 4)
            Transformation from child to parent

        axis : array-like, shape (3,)
            Rotation axis of the joint (defined in the child frame)

        limits : pair of float, optional (default: (-inf, inf))
            Lower and upper joint angle limit

        joint_type : str, optional (default: 'revolute')
            Joint type: revolute, prismatic, or fixed (continuous is the same
            as revolute)
        """
        self.add_transform(from_frame, to_frame, child2parent)
        self._joints[joint_name] = (
            from_frame,
            to_frame,
            child2parent,
            norm_vector(axis),
            limits,
            joint_type,
        )

    def set_joint(self, joint_name: str, value: float):
        """Set joint position.

        Note that joint values are clipped to their limits.

        Parameters
        ----------
        joint_name : str
            Name of the joint

        value : float
            Joint angle in radians in case of revolute joints or position
            in case of prismatic joint.

        Raises
        ------
        KeyError
            If joint_name is unknown
        """
        if joint_name not in self._joints:
            raise KeyError(f"Joint '{joint_name}' is not known")
        from_frame, to_frame, child2parent, axis, limits, joint_type = (
            self._joints[joint_name]
        )
        # this is way faster than np.clip:
        value = min(max(value, limits[0]), limits[1])
        if joint_type == "revolute":
            joint_rotation = matrix_from_axis_angle(np.hstack((axis, (value,))))
            joint2A = transform_from(
                joint_rotation, np.zeros(3), strict_check=self.strict_check
            )
        elif joint_type == "prismatic":
            joint_offset = value * axis
            joint2A = transform_from(
                np.eye(3), joint_offset, strict_check=self.strict_check
            )
        else:
            assert joint_type == "fixed"
            warnings.warn(
                "Trying to set a fixed joint", UserWarning, stacklevel=2
            )
            return
        self.add_transform(
            from_frame,
            to_frame,
            concat(
                joint2A,
                child2parent,
                strict_check=self.strict_check,
                check=self.check,
            ),
        )

    def get_joint_limits(self, joint_name: str) -> tuple[float, float]:
        """Get limits of a joint.

        Parameters
        ----------
        joint_name : str
            Name of the joint

        Returns
        -------
        limits : pair of float
            Lower and upper joint angle limit

        Raises
        ------
        KeyError
            If joint_name is unknown
        """
        if joint_name not in self._joints:
            raise KeyError(f"Joint '{joint_name}' is not known")
        return self._joints[joint_name][4]

    def load_urdf(
        self,
        urdf_xml: str,
        mesh_path: str | None = None,
        package_dir: str | None = None,
    ):
        """Load URDF file into transformation manager.

        Parameters
        ----------
        urdf_xml : str
            Robot definition in URDF

        mesh_path : str, optional (default: None)
            Path in which we search for meshes that are defined in the URDF.
            Meshes will be ignored if it is set to None and no 'package_dir'
            is given.

        package_dir : str, optional (default: None)
            Some URDFs start file names with 'package://' to refer to the ROS
            package in which these files (textures, meshes) are located. This
            variable defines to which path this prefix will be resolved.
        """
        robot_name, links, joints = parse_urdf(
            urdf_xml, mesh_path, package_dir, self.strict_check
        )
        initialize_urdf_transform_manager(self, robot_name, links, joints)

    def plot_visuals(
        self,
        frame: Hashable,
        ax: Axes3D | None = None,
        ax_s: float = 1,
        wireframe: bool = False,
        convex_hull_of_mesh: bool = True,
        alpha: float = 0.3,
    ):  # pragma: no cover
        """Plot all visuals in a given reference frame.

        Visuals can be boxes, spheres, cylinders, or meshes. Note that visuals
        that cannot be connected to the reference frame are omitted.

        Parameters
        ----------
        frame : Hashable
            Reference frame

        ax : Matplotlib 3d axis, optional (default: None)
            If the axis is None, a new 3d axis will be created

        ax_s : float, optional (default: 1)
            Scaling of the new matplotlib 3d axis

        wireframe : bool, optional (default: False)
            Plot wireframe (surface otherwise)

        convex_hull_of_mesh : bool, optional (default: True)
            Displays convex hull of meshes instead of the original mesh. This
            makes plotting a lot faster with complex meshes.

        alpha : float, optional (default: 0.3)
            Alpha value of the surface / wireframe that will be plotted

        Returns
        -------
        ax : Matplotlib 3d axis
            New or old axis
        """
        return self._plot_objects(
            self.visuals, frame, ax, ax_s, wireframe, convex_hull_of_mesh, alpha
        )

    def plot_collision_objects(
        self,
        frame: Hashable,
        ax: Axes3D | None = None,
        ax_s: float = 1,
        wireframe: bool = True,
        convex_hull_of_mesh: bool = True,
        alpha: float = 1.0,
    ):  # pragma: no cover
        """Plot all collision objects in a given reference frame.

        Collision objects can be boxes, spheres, cylinders, or meshes. Note
        that collision objects that cannot be connected to the reference frame
        are omitted.

        Parameters
        ----------
        frame : Hashable
            Reference frame

        ax : Matplotlib 3d axis, optional (default: None)
            If the axis is None, a new 3d axis will be created

        ax_s : float, optional (default: 1)
            Scaling of the new matplotlib 3d axis

        wireframe : bool, optional (default: True)
            Plot wireframe (surface otherwise)

        convex_hull_of_mesh : bool, optional (default: True)
            Displays convex hull of meshes instead of the original mesh. This
            makes plotting a lot faster with complex meshes.

        alpha : float, optional (default: 1)
            Alpha value of the surface / wireframe that will be plotted

        Returns
        -------
        ax : Matplotlib 3d axis
            New or old axis
        """
        return self._plot_objects(
            self.collision_objects,
            frame,
            ax,
            ax_s,
            wireframe,
            convex_hull_of_mesh,
            alpha,
        )

    def _plot_objects(
        self,
        objects,
        frame: Hashable,
        ax: Axes3D | None = None,
        ax_s: float = 1,
        wireframe: bool = True,
        convex_hull_of_mesh: bool = True,
        alpha: float = 1.0,
    ):  # pragma: no cover
        """Plot all objects in a given reference frame.

        Objects can be boxes, spheres, cylinders, or meshes. Note that objects
        that cannot be connected to the reference frame are omitted.

        Parameters
        ----------
        objects : list
            Objects that will be plotted

        frame : Hashable
            Reference frame

        ax : Matplotlib 3d axis, optional (default: None)
            If the axis is None, a new 3d axis will be created

        ax_s : float, optional (default: 1)
            Scaling of the new matplotlib 3d axis

        wireframe : bool, optional (default: True)
            Plot wireframe (surface otherwise)

        convex_hull_of_mesh : bool, optional (default: True)
            Displays convex hull of meshes instead of the original mesh. This
            makes plotting a lot faster with complex meshes.

        alpha : float, optional (default: 1)
            Alpha value of the surface / wireframe that will be plotted

        Returns
        -------
        ax : Matplotlib 3d axis
            New or old axis
        """
        if ax is None:
            from .plot_utils import make_3d_axis

            ax = make_3d_axis(ax_s)
        for obj in objects:
            ax = obj.plot(
                self,
                frame,
                ax,
                wireframe=wireframe,
                convex_hull=convex_hull_of_mesh,
                alpha=alpha,
            )
        return ax


def parse_urdf(
    urdf_xml: str,
    mesh_path: str | None = None,
    package_dir: str | None = None,
    strict_check: bool = True,
) -> tuple[str, list[Link], list[Joint]]:
    """Parse information from URDF file.

    Parameters
    ----------
    urdf_xml : str
        Robot definition in URDF

    mesh_path : str, optional (default: None)
        Path in which we search for meshes that are defined in the URDF.
        Meshes will be ignored if it is set to None and no 'package_dir'
        is given.

    package_dir : str, optional (default: None)
        Some URDFs start file names with 'package://' to refer to the ROS
        package in which these files (textures, meshes) are located. This
        variable defines to which path this prefix will be resolved.

    strict_check : bool, optional (default: True)
        Raise a ValueError if the transformation matrix is not numerically
        close enough to a real transformation matrix. Otherwise we print a
        warning.

    Returns
    -------
    robot_name : str
        Name of the robot

    links : list of Link
        Links of the robot

    joints : list of Joint
        Joints of the robot

    Raises
    ------
    UrdfException
        If URDF is not valid
    """
    # lxml does not allow whitespaces in the beginning
    urdf_xml = urdf_xml.strip()
    # lxml complains about unicode strings that start with unicode encoding
    # declaration. Hence, we have to convert them to bytes first.
    urdf_xml = bytes(urdf_xml.encode("utf-8"))
    try:
        root = etree.XML(
            urdf_xml, parser=etree.XMLParser(recover=True, remove_comments=True)
        )
    except etree.XMLSyntaxError as e:
        raise UrdfException("Invalid XML.") from e

    # URDF XML schema:
    # https://github.com/ros/urdfdom/blob/master/xsd/urdf.xsd

    # If there is an XML namespace (xmlns=...) specified, this will break
    # parsing as the root tag, and the tag of all elements underneath root,
    # will have a {namespace} prefix. As such, normalize the namespace to the
    # default (i.e. no namespace).

    _normalize_namespace(root)

    if root.tag != "robot":
        raise UrdfException("Robot tag is missing.")

    tree = etree.ElementTree(root)

    if "name" not in root.attrib:
        raise UrdfException("Attribute 'name' is missing in robot tag.")

    robot_name = root.attrib["name"]

    materials = dict(
        [_parse_material(material) for material in tree.findall("material")]
    )

    links = [
        _parse_link(link, materials, mesh_path, package_dir, strict_check)
        for link in tree.findall("link")
    ]

    link_names = [link.name for link in links]
    joints = [
        _parse_joint(joint, link_names, strict_check)
        for joint in tree.findall("joint")
    ]

    return robot_name, links, joints


def initialize_urdf_transform_manager(
    tm: UrdfTransformManager,
    robot_name: str,
    links: list[Link],
    joints: list[Joint],
):
    """Initializes transform manager from previously parsed URDF data.

    Parameters
    ----------
    tm : UrdfTransformManager
        Transform manager

    robot_name : str
        Name of the robot

    links : list of Link
        Links of the robot

    joints : list of Joint
        Joints of the robot
    """
    tm.add_transform(links[0].name, robot_name, np.eye(4))
    _add_links(tm, links)
    _add_joints(tm, joints)


def _normalize_namespace(root):
    """Normalizes the namespace of the root node and all elements underneath."""
    root.tag = re.sub(r"\{.*?\}", "", root.tag)
    for element in root.iter():
        element.tag = re.sub(r"\{.*?\}", "", element.tag)


def _parse_material(material):
    """Parse material."""
    if "name" not in material.attrib:
        raise UrdfException("Material name is missing.")
    colors = material.findall("color")
    if len(colors) > 1:
        raise UrdfException("More than one color is not allowed.")
    color = _parse_color(colors[0]) if len(colors) == 1 else None
    # TODO texture is currently ignored
    return material.attrib["name"], color


def _parse_color(color):
    """Parse color."""
    if "rgba" not in color.attrib:
        raise UrdfException("Attribute 'rgba' of color tag is missing.")
    return np.fromstring(color.attrib["rgba"], sep=" ")


def _parse_link(link, materials, mesh_path, package_dir, strict_check):
    """Create link."""
    if "name" not in link.attrib:
        raise UrdfException("Link name is missing.")

    result = Link()
    result.name = link.attrib["name"]

    visuals, visual_transforms = _parse_link_children(
        link, "visual", materials, mesh_path, package_dir, strict_check
    )
    result.visuals = visuals
    result.transforms.extend(visual_transforms)

    collision_objects, collision_object_transforms = _parse_link_children(
        link, "collision", dict(), mesh_path, package_dir, strict_check
    )
    result.collision_objects = collision_objects
    result.transforms.extend(collision_object_transforms)

    inertial = link.find("inertial")
    if inertial is not None:
        result.inertial_frame[:, :] = _parse_origin(inertial, strict_check)
        result.mass = _parse_mass(inertial)
        result.inertia[:, :] = _parse_inertia(inertial)
        result.transforms.append(
            (
                f"inertial_frame:{result.name}",
                result.name,
                result.inertial_frame,
            )
        )

    return result


def _parse_link_children(
    link, child_type, materials, mesh_path, package_dir, strict_check
):
    """Parse collision objects or visuals."""
    children = link.findall(child_type)
    shape_objects = []
    transforms = []
    for i, child in enumerate(children):
        name = "{}:{}/{}".format(
            child_type,
            link.attrib["name"],
            child.attrib.get("name", i),
        )

        color = None
        if child_type == "visual":
            material = child.find("material")
            if material is not None:
                material_name, color = _parse_material(material)
                if color is None and material_name in materials:
                    color = materials[material_name]

        child2link = _parse_origin(child, strict_check)
        transforms.append((name, link.attrib["name"], child2link))

        shape_objects.extend(
            _parse_geometry(child, name, color, mesh_path, package_dir)
        )
    return shape_objects, transforms


def _parse_geometry(child, name, color, mesh_path, package_dir):
    """Parse geometric primitives (box, cylinder, sphere) or meshes."""
    geometry = child.find("geometry")
    if geometry is None:
        raise UrdfException(f"Missing geometry tag in link '{name}'")
    result = []
    for shape_type in ["box", "cylinder", "sphere", "mesh"]:
        shapes = geometry.findall(shape_type)
        Cls = shape_classes[shape_type]
        for shape in shapes:
            shape_object = Cls(
                name, mesh_path=mesh_path, package_dir=package_dir, color=color
            )
            shape_object.parse(shape)
            result.append(shape_object)
    return result


def _parse_origin(entry, strict_check):
    """Parse transformation."""
    origin = entry.find("origin")
    translation = np.zeros(3)
    rotation = np.eye(3)
    if origin is not None:
        if "xyz" in origin.attrib:
            translation = np.fromstring(origin.attrib["xyz"], sep=" ")
        if "rpy" in origin.attrib:
            roll_pitch_yaw = np.fromstring(origin.attrib["rpy"], sep=" ")
            # URDF and KDL use the active convention for rotation matrices.
            # For more details on how the URDF parser handles the
            # conversion from Euler angles, see this blog post:
            # https://orbitalstation.wordpress.com/tag/quaternion/
            rotation = matrix_from_euler(roll_pitch_yaw, 0, 1, 2, True)
    return transform_from(rotation, translation, strict_check=strict_check)


def _parse_mass(inertial):
    """Parse link mass."""
    mass = inertial.find("mass")
    if mass is not None and "value" in mass.attrib:
        return float(mass.attrib["value"])
    else:
        return 0.0


def _parse_inertia(inertial):
    """Parse inertia matrix."""
    inertia = inertial.find("inertia")
    if inertia is None:
        return np.zeros((3, 3))

    ixx = float(inertia.attrib.get("ixx", 0.0))
    iyy = float(inertia.attrib.get("iyy", 0.0))
    izz = float(inertia.attrib.get("izz", 0.0))
    ixy = float(inertia.attrib.get("ixy", 0.0))
    ixz = float(inertia.attrib.get("ixz", 0.0))
    iyz = float(inertia.attrib.get("iyz", 0.0))
    return np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])


def _parse_joint(joint, link_names, strict_check):
    """Create joint object."""
    j = Joint()

    if "name" not in joint.attrib:
        raise UrdfException("Joint name is missing.")
    j.joint_name = joint.attrib["name"]

    if "type" not in joint.attrib:
        raise UrdfException(f"Joint type is missing in joint '{j.joint_name}'.")

    parent = joint.find("parent")
    if parent is None:
        raise UrdfException(f"No parent specified in joint '{j.joint_name}'")
    if "link" not in parent.attrib:
        raise UrdfException(
            f"No parent link name given in joint '{j.joint_name}'."
        )
    j.parent = parent.attrib["link"]
    if j.parent not in link_names:
        raise UrdfException(
            f"Parent link '{j.parent}' of joint '{j.joint_name}' is not "
            "defined."
        )

    child = joint.find("child")
    if child is None:
        raise UrdfException(f"No child specified in joint '{j.joint_name}'")
    if "link" not in child.attrib:
        raise UrdfException(
            f"No child link name given in joint '{j.joint_name}'."
        )
    j.child = child.attrib["link"]
    if j.child not in link_names:
        raise UrdfException(
            f"Child link '{j.child}' of joint '{j.joint_name}' is not "
            "defined."
        )

    j.joint_type = joint.attrib["type"]

    if j.joint_type in ["planar", "floating"]:
        raise UrdfException(f"Unsupported joint type '{j.joint_type}'")
    if j.joint_type not in ["revolute", "continuous", "prismatic", "fixed"]:
        raise UrdfException(
            f"Joint type '{j.joint_type}' is not allowed in a URDF " "document."
        )

    j.child2parent = _parse_origin(joint, strict_check)

    j.joint_axis = np.array([1, 0, 0])
    if j.joint_type in ["revolute", "continuous", "prismatic"]:
        axis = joint.find("axis")
        if axis is not None and "xyz" in axis.attrib:
            j.joint_axis = np.fromstring(axis.attrib["xyz"], sep=" ")

    j.limits = _parse_limits(joint)
    return j


def _parse_limits(joint):
    """Parse joint limits."""
    limit = joint.find("limit")
    lower, upper = float("-inf"), float("inf")
    if limit is not None:
        if "lower" in limit.attrib:
            lower = float(limit.attrib["lower"])
        if "upper" in limit.attrib:
            upper = float(limit.attrib["upper"])
    return lower, upper


def _add_links(tm, links):
    """Add previously parsed links.

    Parameters
    ----------
    tm : UrdfTransformManager
        Transform manager

    links : list of Link
        Joint information from URDF
    """
    for link in links:
        tm.visuals.extend(link.visuals)
        tm.collision_objects.extend(link.collision_objects)

        for from_frame, to_frame, transform in link.transforms:
            tm.add_transform(from_frame, to_frame, transform)


def _add_joints(tm, joints):
    """Add previously parsed joints.

    Parameters
    ----------
    tm : UrdfTransformManager
        Transform manager

    joints : list of Joint
        Joint information from URDF
    """
    for joint in joints:
        if joint.joint_type in ["revolute", "continuous"]:
            tm.add_joint(
                joint.joint_name,
                joint.child,
                joint.parent,
                joint.child2parent,
                joint.joint_axis,
                joint.limits,
                "revolute",
            )
        elif joint.joint_type == "prismatic":
            tm.add_joint(
                joint.joint_name,
                joint.child,
                joint.parent,
                joint.child2parent,
                joint.joint_axis,
                joint.limits,
                "prismatic",
            )
        else:
            assert joint.joint_type == "fixed"
            tm.add_joint(
                joint.joint_name,
                joint.child,
                joint.parent,
                joint.child2parent,
                joint.joint_axis,
                (0.0, 0.0),
                "fixed",
            )


class Link:
    """Link from URDF file.

    This class is only required temporarily while we parse the URDF.

    Attributes
    ----------
    name : str
        Link name

    visuals : list of Geometry
        Visual geometries

    collision_objects : list of Geometry
        Geometries for collision calculation

    transforms : list
        Transformations given as tuples: name of frame A, name of frame B,
        transform A2B

    inertial_frame : array, shape (4, 4)
        Pose of inertial frame with respect to the link

    mass : float
        Mass of the link

    inertia : array, shape (3, 3)
        Inertia matrix
    """

    name: str | None
    visuals: list[Geometry]
    collision_objects: list[Geometry]
    transforms: list[tuple[str, str, np.ndarray]]
    inertial_frame: np.ndarray
    mass: float
    inertia: np.ndarray

    def __init__(self) -> None:
        self.name = None
        self.visuals = []
        self.collision_objects = []
        self.transforms = []
        self.inertial_frame = np.eye(4)
        self.mass = 0.0
        self.inertia = np.zeros((3, 3))


class Joint:
    """Joint from URDF file.

    This class is only required temporarily while we parse the URDF.

    Attributes
    ----------
    child : str
        Name of the child

    parent : str
        Name of the parent frame

    child2parent : array-like, shape (4, 4)
        Transformation from child to parent

    joint_name : str
        Name of the joint that defines the transformation

    joint_axis : array-like, shape (3,)
        Rotation axis of the joint (defined in the child frame)

    joint_type : str
        Either 'fixed' or 'revolute'

    limits : pair of float
        Lower and upper joint angle limit
    """

    child: str | None
    parent: str | None
    child2parent: np.ndarray
    joint_name: str | None
    joint_axis: np.ndarray | None
    joint_type: str
    limits: tuple[float, float]

    def __init__(self) -> None:
        self.child = None
        self.parent = None
        self.child2parent = np.eye(4)
        self.joint_name = None
        self.joint_axis = None
        self.joint_type = "fixed"
        self.limits = float("-inf"), float("inf")


class Geometry:
    """Geometrical object."""

    frame: str
    mesh_path: str | None
    package_dir: str | None
    color: npt.ArrayLike

    def __init__(
        self,
        frame: str,
        mesh_path: str | None,
        package_dir: str | None,
        color: str,
    ):
        self.frame = frame
        self.mesh_path = mesh_path
        self.package_dir = package_dir
        self.color = color

    def parse(self, xml: Element):
        """Parse parameters of geometry."""

    def plot(
        self,
        tm: UrdfTransformManager,
        frame: Hashable,
        ax: Axes3D | None = None,
        alpha: float = 0.3,
        wireframe: bool = True,
        convex_hull: bool = True,
    ):
        """Plot geometry."""


class Box(Geometry):
    """Geometrical object: box."""

    size: np.ndarray

    def __init__(
        self,
        frame: str,
        mesh_path: str | None,
        package_dir: str | None,
        color: str,
    ):
        super().__init__(frame, mesh_path, package_dir, color)
        self.size = np.zeros(3)

    def parse(self, xml: Element):
        """Parse box size."""
        if "size" in xml.attrib:
            self.size[:] = np.fromstring(xml.attrib["size"], sep=" ")

    def plot(
        self,
        tm: UrdfTransformManager,
        frame: Hashable,
        ax: Axes3D | None = None,
        alpha: float = 0.3,
        wireframe: bool = True,
        convex_hull: bool = True,
    ) -> Axes3D:  # pragma: no cover
        """Plot box."""
        A2B = tm.get_transform(self.frame, frame)
        color = self.color if self.color is not None else "k"
        from .plot_utils import plot_box

        return plot_box(
            ax, self.size, A2B, wireframe=wireframe, alpha=alpha, color=color
        )


class Sphere(Geometry):
    """Geometrical object: sphere."""

    radius: float

    def __init__(
        self,
        frame: str,
        mesh_path: str | None,
        package_dir: str | None,
        color: str,
    ):
        super().__init__(frame, mesh_path, package_dir, color)
        self.radius = 0.0

    def parse(self, xml: Element):
        """Parse sphere radius."""
        if "radius" not in xml.attrib:
            raise UrdfException("Sphere has no radius.")
        self.radius = float(xml.attrib["radius"])

    def plot(
        self,
        tm: UrdfTransformManager,
        frame: Hashable,
        ax: Axes3D | None = None,
        alpha: float = 0.3,
        wireframe: bool = True,
        convex_hull: bool = True,
    ) -> Axes3D:  # pragma: no cover
        """Plot sphere."""
        center = tm.get_transform(self.frame, frame)[:3, 3]
        color = self.color if self.color is not None else "k"
        from .plot_utils import plot_sphere

        return plot_sphere(
            ax,
            self.radius,
            center,
            wireframe=wireframe,
            alpha=alpha,
            color=color,
        )


class Cylinder(Geometry):
    """Geometrical object: cylinder."""

    radius: float
    length: float

    def __init__(
        self,
        frame: str,
        mesh_path: str | None,
        package_dir: str | None,
        color: str,
    ):
        super().__init__(frame, mesh_path, package_dir, color)
        self.radius = 0.0
        self.length = 0.0

    def parse(self, xml: Element):
        """Parse cylinder radius and length."""
        if "radius" not in xml.attrib:
            raise UrdfException("Cylinder has no radius.")
        self.radius = float(xml.attrib["radius"])
        if "length" not in xml.attrib:
            raise UrdfException("Cylinder has no length.")
        self.length = float(xml.attrib["length"])

    def plot(
        self,
        tm: UrdfTransformManager,
        frame: Hashable,
        ax: Axes3D | None = None,
        alpha: float = 0.3,
        wireframe: bool = True,
        convex_hull: bool = True,
    ) -> Axes3D:  # pragma: no cover
        """Plot cylinder."""
        A2B = tm.get_transform(self.frame, frame)
        color = self.color if self.color is not None else "k"
        from .plot_utils import plot_cylinder

        return plot_cylinder(
            ax,
            self.length,
            self.radius,
            0.0,
            A2B,
            wireframe=wireframe,
            alpha=alpha,
            color=color,
        )


class Mesh(Geometry):
    """Geometrical object: mesh."""

    filename: str | None
    scale: np.ndarray

    def __init__(
        self,
        frame: str,
        mesh_path: str | None,
        package_dir: str | None,
        color: str,
    ):
        super().__init__(frame, mesh_path, package_dir, color)
        self.filename = None
        self.scale = np.ones(3)

    def parse(self, xml: Element):
        """Parse mesh filename and scale."""
        if self.mesh_path is None and self.package_dir is None:
            self.filename = None
        else:
            if "filename" not in xml.attrib:
                raise UrdfException("Mesh has no filename.")
            if self.mesh_path is not None:
                self.filename = os.path.join(
                    self.mesh_path, xml.attrib["filename"]
                )
            else:
                assert self.package_dir is not None
                prefix = "package://"
                self.filename = xml.attrib["filename"]
                if self.filename.startswith(prefix):
                    self.filename = os.path.join(
                        self.package_dir, self.filename[len(prefix) :]
                    )
            if "scale" in xml.attrib:
                self.scale = np.fromstring(xml.attrib["scale"], sep=" ")

    def plot(
        self,
        tm: UrdfTransformManager,
        frame: Hashable,
        ax: Axes3D | None = None,
        alpha: float = 0.3,
        wireframe: bool = True,
        convex_hull: bool = True,
    ) -> Axes3D:  # pragma: no cover
        """Plot mesh."""
        from .plot_utils import plot_mesh

        A2B = tm.get_transform(self.frame, frame)
        color = self.color if self.color is not None else "k"
        return plot_mesh(
            ax,
            self.filename,
            A2B,
            self.scale,
            wireframe=wireframe,
            convex_hull=convex_hull,
            alpha=alpha,
            color=color,
        )


shape_classes = {
    "box": Box,
    "sphere": Sphere,
    "cylinder": Cylinder,
    "mesh": Mesh,
}


class UrdfException(Exception):
    """Exception while parsing URDF files."""
