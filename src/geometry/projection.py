from math import prod

import torch
import torch.nn.functional as F
from einops import einsum, rearrange, reduce, repeat
from jaxtyping import Bool, Float, Int64
from torch import Tensor


def homogenize_points(
    points: Float[Tensor, "*batch dim"],
) -> Float[Tensor, "*batch dim+1"]:
    """Convert batched points (xyz) to (xyz1)."""
    return torch.cat([points, torch.ones_like(points[..., :1])], dim=-1)


def homogenize_vectors(
    vectors: Float[Tensor, "*batch dim"],
) -> Float[Tensor, "*batch dim+1"]:
    """Convert batched vectors (xyz) to (xyz0)."""
    return torch.cat([vectors, torch.zeros_like(vectors[..., :1])], dim=-1)


def transform_rigid(
    homogeneous_coordinates: Float[Tensor, "*#batch dim"],
    transformation: Float[Tensor, "*#batch dim dim"],
) -> Float[Tensor, "*batch dim"]:
    """Apply a rigid-body transformation to points or vectors."""
    return einsum(transformation, homogeneous_coordinates, "... i j, ... j -> ... i")


def transform_cam2world(
    homogeneous_coordinates: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim dim"],
) -> Float[Tensor, "*batch dim"]:
    """Transform points from 3D camera coordinates to 3D world coordinates."""
    return transform_rigid(homogeneous_coordinates, extrinsics)


def transform_world2cam(
    homogeneous_coordinates: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim dim"],
) -> Float[Tensor, "*batch dim"]:
    """Transform points from 3D world coordinates to 3D camera coordinates."""
    return transform_rigid(homogeneous_coordinates, extrinsics.inverse())


def project_camera_space(
    points: Float[Tensor, "*#batch dim"],
    intrinsics: Float[Tensor, "*#batch dim dim"],
    epsilon: float = torch.finfo(torch.float32).eps,
    infinity: float = 1e8,
) -> Float[Tensor, "*batch dim-1"]:
    points = points / (points[..., -1:] + epsilon)
    points = points.nan_to_num(posinf=infinity, neginf=-infinity)
    points = einsum(intrinsics, points, "... i j, ... j -> ... i")
    return points[..., :-1]


def project(
    points: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim+1 dim+1"],
    intrinsics: Float[Tensor, "*#batch dim dim"],
    epsilon: float = torch.finfo(torch.float32).eps,
) -> tuple[
    Float[Tensor, "*batch dim-1"],  # xy coordinates
    Bool[Tensor, " *batch"],  # whether points are in front of the camera
]:
    points = homogenize_points(points)
    points = transform_world2cam(points, extrinsics)[..., :-1]
    in_front_of_camera = points[..., -1] >= 0
    return project_camera_space(points, intrinsics, epsilon=epsilon), in_front_of_camera


def unproject(
    coordinates: Float[Tensor, "*#batch dim"],
    z: Float[Tensor, "*#batch"],
    intrinsics: Float[Tensor, "*#batch dim+1 dim+1"],
    ray_depth_mode: bool=False,
) -> Float[Tensor, "*batch dim+1"]:
    """Unproject 2D camera coordinates with the given Z values."""

    # Apply the inverse intrinsics to the coordinates.
    coordinates = homogenize_points(coordinates)
    ray_directions = einsum(
        intrinsics.inverse(), coordinates, "... i j, ... j -> ... i"
    )
    if ray_depth_mode:
        ray_directions = ray_directions / ray_directions.norm(dim=-1, keepdim=True)

    # Apply the supplied depth values.
    return ray_directions * z[..., None]


def ray_depth_to_z(
    depth: Float[Tensor, "b v h w"],
    intrinsics: Float[Tensor, "b v 3 3"]
) -> Float[Tensor, "b v h w"]:
    """Transform ray depth into z values."""
    b, v, h, w = depth.shape
    device = depth.device
    K = rearrange(intrinsics, "b v i j -> b v () () i j")

    xy_ray, _ = sample_image_grid((h, w), device)   # (h, w, 2)
    xy_ray = repeat(xy_ray, "h w xy -> b v h w xy", b=b, v=v)
    xyz = unproject(xy_ray, depth, K, ray_depth_mode=True)  # (b, v, h, w, 3)
    return xyz[..., -1]


def get_world_rays(
    coordinates: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim+2 dim+2"],
    intrinsics: Float[Tensor, "*#batch dim+1 dim+1"],
    normalize: bool = True, # True when used for ray depth, False when used for z value
) -> tuple[
    Float[Tensor, "*batch dim+1"],  # origins
    Float[Tensor, "*batch dim+1"],  # directions
]:
    # Get camera-space ray directions.
    directions = unproject(
        coordinates,
        torch.ones_like(coordinates[..., 0]),
        intrinsics,
    )
    if normalize:
        directions = directions / directions.norm(dim=-1, keepdim=True)

    # Transform ray directions to world coordinates.
    directions = homogenize_vectors(directions)
    directions = transform_cam2world(directions, extrinsics)[..., :-1]

    # Tile the ray origins to have the same shape as the ray directions.
    origins = extrinsics[..., :-1, -1].broadcast_to(directions.shape)

    return origins, directions

def transform_normal_world2cam(
    normals: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim+1 dim+1"],
) -> Float[Tensor, "*batch dim"]:
    """Transform normals from 3D world coordinates to 3D camera coordinates."""
    rotation_world2cam = extrinsics[..., :3, :3].inverse()
    outputs = torch.matmul(rotation_world2cam, normals[..., None])
    return torch.nn.functional.normalize(outputs, dim=-2).squeeze(-1)

def transform_normal_cam2world(
    normals: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim+1 dim+1"],
) -> Float[Tensor, "*batch dim"]:
    """Transform normals from 3D camera coordinates to 3D world coordinates."""
    rotation_cam2world = extrinsics[..., :3, :3]
    outputs = torch.matmul(rotation_cam2world, normals[..., None])
    return torch.nn.functional.normalize(outputs, dim=-2).squeeze(-1)

def transform_normal_world2cam_with_flip(
    normals: Float[Tensor, "*#batch dim"],
    means: Float[Tensor, "*#batch dim"],
    extrinsics: Float[Tensor, "*#batch dim+1 dim+1"],
) -> Float[Tensor, "*batch dim"]:
    directions = F.normalize(means - extrinsics[..., :-1, -1], dim=-1)
    flip = einsum(directions, normals, "... xyz, ... xyz -> ...") > 0
    normals_cam = transform_normal_world2cam(normals, extrinsics)
    normals_cam[flip] *= -1
    return normals_cam

def depth_to_normals(
    depth: Float[Tensor, "*#batch h w"],
    intrinsics: Float[Tensor, "*#batch 3 3"], 
) -> Float[Tensor, "*batch h w 3"]:
    # conver to camera position
    h, w = depth.shape[-2:]
    device = depth.device
    K = intrinsics.unsqueeze(-3).unsqueeze(-3)

    xy_ray, _ = sample_image_grid((h, w), device)   # (h, w, 2)
    tgt_shape = (*depth.shape, 2)   # (..., h, w, 2)
    for _ in range(len(depth.shape) - 3):
        xy_ray = xy_ray.unsqueeze(0)
    xy_ray = xy_ray.expand(tgt_shape)
    camPos = unproject(xy_ray, depth, K)  # (*b, h, w, 3)
    # mask = rearrange(mask, "b h w -> b h w ()")

    p = torch.nn.functional.pad(camPos.view(-1, h, w, 3), [0, 0, 1, 1, 1, 1], mode='replicate')
    # mask = torch.nn.functional.pad(mask.to(torch.float32), [0, 0, 1, 1, 1, 1], mode='replicate').to(torch.bool)

    p_c = (p[:, 1:-1, 1:-1, :]      )
    p_u = (p[:,  :-2, 1:-1, :] - p_c)
    p_l = (p[:, 1:-1,  :-2, :] - p_c)
    p_b = (p[..., 2:  , 1:-1, :] - p_c)
    p_r = (p[..., 1:-1, 2:  , :] - p_c)

    n_ul = torch.cross(p_u, p_l)
    n_ur = torch.cross(p_r, p_u)
    n_br = torch.cross(p_b, p_r)
    n_bl = torch.cross(p_l, p_b)
    
    n = n_ul + n_ur + n_br + n_bl

    n = torch.nn.functional.normalize(n, dim=-1)
    return n.view_as(camPos)

def find_rotation_quaternion(
        src_vec: Float[Tensor, "*#batch 3"],
        tgt_vec: Float[Tensor, "*#batch 3"],
    ) -> Float[Tensor, "*batch 4"]:
    """
    Find the quaternion that rotates src_vec to tgt_vec.
    !!!! This Function has BUGS !!!!
    Warning: This is in 'xyzw' format.
    """
    assert src_vec.shape[-1] == 3 and tgt_vec.shape[-1] == 3, "src_vec and tgt_vec must be 3D vectors"

    src_vec = torch.nn.functional.normalize(src_vec, dim=-1)
    tgt_vec = torch.nn.functional.normalize(tgt_vec, dim=-1)
    axis = torch.cross(src_vec, tgt_vec)
    cos_angle = torch.sum(src_vec * tgt_vec, dim=-1)
    angle = torch.acos(cos_angle)
    
    quaternion = torch.zeros((*src_vec.shape[:-1], 4), device=src_vec.device)
    norm = torch.norm(axis, dim=-1)
    norm_mask = norm < 1e-6
    angle_mask = cos_angle > 0.9999


    quaternion[norm_mask & angle_mask] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=src_vec.device)
    axis_ref = torch.zeros_like(src_vec)
    axis_ref[..., 0] = 1.0
    axis_0 = torch.zeros((*src_vec.shape[:-1], 4), device=src_vec.device)
    axis_0[..., 1:] = torch.cross(src_vec, axis_ref)
    axis_0[..., 1:] = torch.nn.functional.normalize(axis_0[..., 1:], dim=-1)
    axis_mask = torch.norm(axis_0[..., 1:], dim=-1) < 1e-6
    quaternion[norm_mask & ~angle_mask & ~axis_mask] = axis_0[norm_mask & ~angle_mask & ~axis_mask]

    axis_ref[..., 0] = 0.0
    axis_ref[..., 1] = 1.0
    axis_0 = torch.zeros((*src_vec.shape[:-1], 4), device=src_vec.device)
    axis_0[..., 1:] = torch.cross(src_vec, axis_ref)
    axis_0[..., 1:] = torch.nn.functional.normalize(axis_0[..., 1:], dim=-1)
    quaternion[norm_mask & ~angle_mask & axis_mask] = axis_0[norm_mask & ~angle_mask & axis_mask]
    
    axis = torch.nn.functional.normalize(axis, dim=-1)
    
    q_w = torch.cos(angle / 2)
    q_xyz = axis * torch.sin(angle.unsqueeze(-1) / 2)
    q = torch.cat([q_w.unsqueeze(-1), q_xyz], dim=-1)
    quaternion[~norm_mask] = q[~norm_mask]
    
    # wxyz -> xyzw
    return quaternion.roll(shifts=-1, dims=-1)

def sample_image_grid(
    shape: tuple[int, ...],
    device: torch.device = torch.device("cpu"),
) -> tuple[
    Float[Tensor, "*shape dim"],  # float coordinates (xy indexing)
    Int64[Tensor, "*shape dim"],  # integer indices (ij indexing)
]:
    """Get normalized (range 0 to 1) coordinates and integer indices for an image."""

    # Each entry is a pixel-wise integer coordinate. In the 2D case, each entry is a
    # (row, col) coordinate.
    indices = [torch.arange(length, device=device) for length in shape]
    stacked_indices = torch.stack(torch.meshgrid(*indices, indexing="ij"), dim=-1)

    # Each entry is a floating-point coordinate in the range (0, 1). In the 2D case,
    # each entry is an (x, y) coordinate.
    coordinates = [(idx + 0.5) / length for idx, length in zip(indices, shape)]
    coordinates = reversed(coordinates)
    coordinates = torch.stack(torch.meshgrid(*coordinates, indexing="xy"), dim=-1)

    return coordinates, stacked_indices


def sample_training_rays(
    image: Float[Tensor, "batch view channel ..."],
    intrinsics: Float[Tensor, "batch view dim dim"],
    extrinsics: Float[Tensor, "batch view dim+1 dim+1"],
    num_rays: int,
) -> tuple[
    Float[Tensor, "batch ray dim"],  # origins
    Float[Tensor, "batch ray dim"],  # directions
    Float[Tensor, "batch ray 3"],  # sampled color
]:
    device = extrinsics.device
    b, v, _, *grid_shape = image.shape

    # Generate all possible target rays.
    xy, _ = sample_image_grid(tuple(grid_shape), device)
    origins, directions = get_world_rays(
        rearrange(xy, "... d -> ... () () d"),
        extrinsics,
        intrinsics,
    )
    origins = rearrange(origins, "... b v xy -> b (v ...) xy", b=b, v=v)
    directions = rearrange(directions, "... b v xy -> b (v ...) xy", b=b, v=v)
    pixels = rearrange(image, "b v c ... -> b (v ...) c")

    # Sample random rays.
    num_possible_rays = v * prod(grid_shape)
    ray_indices = torch.randint(num_possible_rays, (b, num_rays), device=device)
    batch_indices = repeat(torch.arange(b, device=device), "b -> b n", n=num_rays)

    return (
        origins[batch_indices, ray_indices],
        directions[batch_indices, ray_indices],
        pixels[batch_indices, ray_indices],
    )


def intersect_rays(
    origins_x: Float[Tensor, "*#batch 3"],
    directions_x: Float[Tensor, "*#batch 3"],
    origins_y: Float[Tensor, "*#batch 3"],
    directions_y: Float[Tensor, "*#batch 3"],
    eps: float = 1e-5,
    inf: float = 1e10,
) -> Float[Tensor, "*batch 3"]:
    """Compute the least-squares intersection of rays. Uses the math from here:
    https://math.stackexchange.com/a/1762491/286022
    """

    # Broadcast the rays so their shapes match.
    shape = torch.broadcast_shapes(
        origins_x.shape,
        directions_x.shape,
        origins_y.shape,
        directions_y.shape,
    )
    origins_x = origins_x.broadcast_to(shape)
    directions_x = directions_x.broadcast_to(shape)
    origins_y = origins_y.broadcast_to(shape)
    directions_y = directions_y.broadcast_to(shape)

    # Detect and remove batch elements where the directions are parallel.
    parallel = einsum(directions_x, directions_y, "... xyz, ... xyz -> ...") > 1 - eps
    origins_x = origins_x[~parallel]
    directions_x = directions_x[~parallel]
    origins_y = origins_y[~parallel]
    directions_y = directions_y[~parallel]

    # Stack the rays into (2, *shape).
    origins = torch.stack([origins_x, origins_y], dim=0)
    directions = torch.stack([directions_x, directions_y], dim=0)
    dtype = origins.dtype
    device = origins.device

    # Compute n_i * n_i^T - eye(3) from the equation.
    n = einsum(directions, directions, "r b i, r b j -> r b i j")
    n = n - torch.eye(3, dtype=dtype, device=device).broadcast_to((2, 1, 3, 3))

    # Compute the left-hand side of the equation.
    lhs = reduce(n, "r b i j -> b i j", "sum")

    # Compute the right-hand side of the equation.
    rhs = einsum(n, origins, "r b i j, r b j -> r b i")
    rhs = reduce(rhs, "r b i -> b i", "sum")

    # Left-matrix-multiply both sides by the pseudo-inverse of lhs to find p.
    result = torch.linalg.lstsq(lhs, rhs).solution

    # Handle the case of parallel lines by setting depth to infinity.
    result_all = torch.ones(shape, dtype=dtype, device=device) * inf
    result_all[~parallel] = result
    return result_all


def get_fov(intrinsics: Float[Tensor, "batch 3 3"]) -> Float[Tensor, "batch 2"]:
    intrinsics_inv = intrinsics.inverse()

    def process_vector(vector):
        vector = torch.tensor(vector, dtype=torch.float32, device=intrinsics.device)
        vector = einsum(intrinsics_inv, vector, "b i j, j -> b i")
        return vector / vector.norm(dim=-1, keepdim=True)

    left = process_vector([0, 0.5, 1])
    right = process_vector([1, 0.5, 1])
    top = process_vector([0.5, 0, 1])
    bottom = process_vector([0.5, 1, 1])
    fov_x = (left * right).sum(dim=-1).acos()
    fov_y = (top * bottom).sum(dim=-1).acos()
    return torch.stack((fov_x, fov_y), dim=-1)
