from dataclasses import dataclass
from .mesh_exporter import GSMeshExporter
from typing import Literal, Optional, Tuple, Union
from pathlib import Path
from einops import rearrange, repeat

from jaxtyping import Float
from torch import Tensor

from ..dataset.types import BatchedExample
from ..model.decoder.decoder import DecoderOutput
from ..model.types import Gaussians

from ..geometry.projection import *
from ..model.decoder.cuda_splatting import get_projection_matrix

import open3d as o3d
import numpy as np
import torch

@dataclass
class TsdfGs2dCfg:
    voxel_size: float = 0.005
    """Mesh: voxel size for TSDF"""
    sdf_truc: float = 0.1
    """Mesh: truncation value for TSDF"""
    depth_truc: float = 5.0
    """Mesh: Max depth range for TSDF"""
    num_cluster: int = 50
    """Mesh: number of connected clusters to export"""
    bounded: bool = True
    """Mesh: Using bounded or unbounded mode for meshing"""
    mesh_res: int = 1024
    """Mesh: resolution for unbounded mesh extraction"""
    use_train_view: bool = True
    """Use Training Views to Sample Points"""
    use_val_view: bool = True
    """Use Validation Views to Sample Points"""

@dataclass
class TsdfGs2dCfgWrapper:
    tsdf_gs2d: TsdfGs2dCfg

class TsdfGs2d(GSMeshExporter[TsdfGs2dCfg, TsdfGs2dCfgWrapper]):
    """
    TSDF fusion (2DGS ver)
    """
    
    @torch.no_grad()
    def extract_mesh_bounded(self, mask_background=True):
        """
        Perform TSDF fusion given a fixed depth range, used in the paper.
        
        voxel_size: the voxel size of the volume
        sdf_trunc: truncation value
        depth_trunc: maximum depth range, should depended on the scene's scales
        mask_backgrond: whether to mask backgroud, only works when the dataset have masks

        return o3d.mesh
        """

        self.estimate_bounding_sphere()

        voxel_size = self.cfg.voxel_size
        sdf_trunc = self.cfg.sdf_truc
        depth_trunc = self.cfg.depth_truc
        mesh_res = self.cfg.mesh_res

        depth_trunc = (self.radius * 2.0) if depth_trunc < 0  else depth_trunc
        voxel_size = (depth_trunc / mesh_res) if voxel_size < 0 else voxel_size
        sdf_trunc = 5.0 * voxel_size if sdf_trunc < 0 else sdf_trunc

        print("Running tsdf volume integration ...")
        # print(f'voxel_size: {voxel_size}')
        # print(f'sdf_trunc: {sdf_trunc}')
        # print(f'depth_truc: {depth_trunc}')

        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length= voxel_size,
            sdf_trunc=sdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
        )

        all_intrinsics, all_extrinsics = [], []
        for i in range(len(self.extrinsics)):
            rgb = self.rgbmaps[i]
            depth = self.depthmaps[i]
            
            # if we have mask provided, use it
            if mask_background:
                depth[(self.gt_alpha_masks[i] < 0.5)] = 0

            # make open3d rgbd
            depth = depth.unsqueeze(0)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(np.asarray(rgb.permute(1,2,0).cpu().numpy() * 255, order="C", dtype=np.uint8)),
                o3d.geometry.Image(np.asarray(depth.permute(1,2,0).cpu().numpy(), order="C")),
                depth_trunc = depth_trunc, convert_rgb_to_intensity=False,
                depth_scale = 1.0
            )

            h, w = rgb.shape[1:]
            intrinsic = self.convert_intrinsics(self.intrinsics[i], self.projections[i], w, h)
            if i > 1:
                all_intrinsics.append(intrinsic.intrinsic_matrix)
                all_extrinsics.append(np.array(self.extrinsics[i]))
            volume.integrate(rgbd, intrinsic=intrinsic, extrinsic=self.extrinsics[i])
        mesh = volume.extract_triangle_mesh()
        return mesh
    
    def main(
        self,
        prediction_train: DecoderOutput,
        prediction_val: DecoderOutput,
        batch: BatchedExample,
        gaussians: Gaussians,
        output: str,
    ):
        """
        Main function for TSDF fusion
        """
        output_dir = Path(output)
        if not output_dir.exists():
            output_dir.mkdir(parents=True)
        
        self.extrinsics, self.intrinsics, self.projections = [], [], []
        self.rgbmaps, self.depthmaps, self.gt_alpha_masks = [], [], []

        if self.cfg.use_train_view:
            assert prediction_train.depth is not None
            depths = prediction_train.depth[0].clone().detach()
            images = prediction_train.color[0].clone().detach()
            masks = batch["context"]["mask"][0].clone().detach()
            projection_matrix = prediction_train.projection_matrix[0].clone().detach()

            v = depths.shape[0]
            for i in range(v):
                self.extrinsics.append(batch["context"]["extrinsics"][0, i].double().inverse().cpu().numpy())
                self.intrinsics.append(batch["context"]["intrinsics"][0, i].double().cpu().numpy())
                self.projections.append(projection_matrix[i].double().cpu().numpy())
                self.rgbmaps.append(images[i])
                self.depthmaps.append(depths[i])
                self.gt_alpha_masks.append(masks[i, 0])
        
        if self.cfg.use_val_view:
            assert prediction_val.depth is not None
            depths = prediction_val.depth[0].clone().detach()
            images = prediction_val.color[0].clone().detach()
            masks = batch["target"]["mask"][0].clone().detach()
            projection_matrix = prediction_val.projection_matrix[0].clone().detach()
            
            v = depths.shape[0]
            for i in range(v):
                self.extrinsics.append(batch["target"]["extrinsics"][0, i].double().inverse().cpu().numpy())
                self.intrinsics.append(batch["target"]["intrinsics"][0, i].double().cpu().numpy())
                self.projections.append(projection_matrix[i].double().cpu().numpy())
                self.rgbmaps.append(images[i])
                self.depthmaps.append(depths[i])
                self.gt_alpha_masks.append(masks[i, 0])
        
        if self.cfg.bounded:
            mesh = self.extract_mesh_bounded()
        else:
            raise NotImplementedError("Not implemented")
        print(mesh)
        o3d.io.write_triangle_mesh(
                str(output_dir / "TSDF_2dgs_mesh.ply"),
                mesh,
        )
        mesh_post = self.post_process_mesh(mesh, self.cfg.num_cluster)
        print(mesh_post)
        o3d.io.write_triangle_mesh(
                str(output_dir / "TSDF_2dgs_post_mesh.ply"),
                mesh_post,
        )

        return str(output_dir / "TSDF_2dgs_post_mesh.ply")

    
    def convert_intrinsics(self, intrinsics: np.ndarray, projection: np.ndarray, w: int, h: int) -> o3d.camera.PinholeCameraIntrinsic:
        """
        Convert intrinsics from 3x3 to 4x4 matrix
        """

        ndc2pix = np.array([
            [w / 2, 0, 0, (w - 1) / 2],
            [0, h / 2, 0, (h - 1) / 2],
            [0, 0, 0, 1]]).T
        intrins = (projection @ ndc2pix)[:3,:3].T
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width = w,
            height = h,
            cx = intrins[0,2].item(),
            cy = intrins[1,2].item(), 
            fx = intrins[0,0].item(), 
            fy = intrins[1,1].item()
        )
        return intrinsic

    
    def estimate_bounding_sphere(self):
        def focus_point_fn(poses: np.ndarray) -> np.ndarray:
            """Calculate nearest point to all focal axes in poses."""
            directions, origins = poses[:, :3, 2:3], poses[:, :3, 3:4]
            m = np.eye(3) - directions * np.transpose(directions, [0, 2, 1])
            mt_m = np.transpose(m, [0, 2, 1]) @ m
            focus_pt = np.linalg.inv(mt_m.mean(0)) @ (mt_m @ origins).mean(0)[:, 0]
            return focus_pt
        
        torch.cuda.empty_cache()
        c2ws = np.array(self.extrinsics)
        poses = c2ws[:, :3, :] @ np.diag([1, -1, -1, 1])
        center = focus_point_fn(poses)
        self.radius = np.linalg.norm(c2ws[:,:3,3] - center, axis=-1).min()
        self.center = torch.from_numpy(center).float().cuda()
        # print(f"The estimated bounding radius is {self.radius:.2f}")
        # print(f"Use at least {2.0 * self.radius:.2f} for depth_trunc")
    
    def post_process_mesh(self, mesh, cluster_to_keep=1000):
        """
        Post-process a mesh to filter out floaters and disconnected parts
        """
        import copy
        print("post processing the mesh to have {} clusters".format(cluster_to_keep))
        mesh_0 = copy.deepcopy(mesh)
        with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
                triangle_clusters, cluster_n_triangles, cluster_area = (mesh_0.cluster_connected_triangles())

        triangle_clusters = np.asarray(triangle_clusters)
        cluster_n_triangles = np.asarray(cluster_n_triangles)
        cluster_area = np.asarray(cluster_area)
        if cluster_to_keep > len(cluster_n_triangles):
            cluster_to_keep = len(cluster_n_triangles)
        n_cluster = np.sort(cluster_n_triangles.copy())[-cluster_to_keep]
        n_cluster = max(n_cluster, 50) # filter meshes smaller than 50
        triangles_to_remove = cluster_n_triangles[triangle_clusters] < n_cluster
        mesh_0.remove_triangles_by_mask(triangles_to_remove)
        mesh_0.remove_unreferenced_vertices()
        mesh_0.remove_degenerate_triangles()
        print("num vertices raw {}".format(len(mesh.vertices)))
        print("num vertices post {}".format(len(mesh_0.vertices)))
        return mesh_0
