import torch
import torch.nn as nn
import torch.nn.functional as F
from .submodules import UpSampleBN, UpSampleGN, norm_normalize, sample_points, quaternion_to_normals

class NormalPredictor(nn.Module):
    def __init__(self,
                 input_4_channel,
                 input_2_channel,
                 input_1_channel,
                 base_channel=64,
                 hidden_channel=128,
                 sampling_ratio=0.4,
                 importance_ratio=0.7,):
        super(NormalPredictor, self).__init__()

        # hyper-parameter for sampling
        self.sampling_ratio = sampling_ratio
        self.importance_ratio = importance_ratio
        self.architecture = 'GN'

        # feature-map
        self.conv2 = nn.Conv2d(input_4_channel, base_channel * 4, kernel_size=1, stride=1, padding=0)
        if self.architecture == 'BN':
            self.up1 = UpSampleBN(skip_input=base_channel * 4 + input_2_channel, output_features=base_channel * 2)
            self.up2 = UpSampleBN(skip_input=base_channel * 2 + input_1_channel, output_features=base_channel)

        elif self.architecture == 'GN':
            self.up1 = UpSampleGN(skip_input=base_channel * 4 + input_2_channel, output_features=base_channel * 2)
            self.up2 = UpSampleGN(skip_input=base_channel * 2 + input_1_channel, output_features=base_channel)

        else:
            raise Exception('invalid architecture')

        # produces 1/4 res output
        self.out_conv_res4 = nn.Conv2d(base_channel * 4, 5, kernel_size=3, stride=1, padding=1)

        # produces 1/2 res output
        self.out_conv_res2 = nn.Sequential(
            nn.Conv1d(base_channel * 2 + 5, hidden_channel, kernel_size=1), nn.GELU(),
            # nn.Conv1d(hidden_channel, hidden_channel, kernel_size=1), nn.GELU(),
            # nn.Conv1d(hidden_channel, hidden_channel, kernel_size=1), nn.GELU(),
            nn.Conv1d(hidden_channel, 5, kernel_size=1),
        )

        # produces full res output
        self.out_conv_res1 = nn.Sequential(
            nn.Conv1d(base_channel + 5, hidden_channel, kernel_size=1), nn.GELU(),
            # nn.Conv1d(hidden_channel, hidden_channel, kernel_size=1), nn.GELU(),
            # nn.Conv1d(hidden_channel, hidden_channel, kernel_size=1), nn.GELU(),
            nn.Conv1d(hidden_channel, 5, kernel_size=1),
        )

    def forward(self, x_4, x_2, x, gt_norm_mask=None, mode='test'):

        x_d2 = self.conv2(x_4)                          # x_d0 : [2, 256, H/4, W/4]      1/4 res
        x_d3 = self.up1(x_d2, x_2)                      # x_d1 : [2, 128, H/2, W/2]      1/2 res
        x_d4 = self.up2(x_d3, x)                        # x_d2 : [2, 64, H, W]           1/1 res

        # 1/8 res output
        out_res4 = self.out_conv_res4(x_d2)             # out_res4: [2, 5, H/4, W/4]      1/8 res output
        out_res4 = norm_normalize(out_res4)             # out_res4: [2, 5, H/4, W/4]      1/8 res output

        normal_res4 = quaternion_to_normals(out_res4[:, :4])
        final_out_res4 = torch.cat([normal_res4, out_res4[:, 4:]], dim=1)

        ################################################################################################################
        # out_res2
        ################################################################################################################

        if mode == 'train':

            # upsampling ... out_res4: [2, 5, 120, 160] -> out_res4_res2: [2, 5, 240, 320]
            out_res4_res2 = F.interpolate(final_out_res4, scale_factor=2, mode='bilinear', align_corners=True)
            B, _, H, W = out_res4_res2.shape

            # samples: [B, 1, N, 2]
            point_coords_res2, rows_int, cols_int = sample_points(out_res4_res2.detach(), gt_norm_mask,
                                                                  sampling_ratio=self.sampling_ratio,
                                                                  beta=self.importance_ratio)

            feat_map = x_d3
            init_pred = F.interpolate(out_res4, scale_factor=2, mode='bilinear', align_corners=True)
            feat_map = torch.cat([feat_map, init_pred], dim=1)
            B, C, H, W = feat_map.shape

            out_res2 = self.out_conv_res2(feat_map.view(B, C, -1))
            out_res2 = norm_normalize(out_res2)
            out_res2 = out_res2.view(B, 5, H, W)

            normal_res2 = quaternion_to_normals(out_res2[:, :4])
            final_out_res2 = torch.cat([normal_res2, out_res2[:, 4:]], dim=1)
            samples_pred_res2 = F.grid_sample(final_out_res2, point_coords_res2, mode='bilinear', align_corners=True).squeeze(-2)
            
            # out_res2 = norm_normalize(out_res2, kappa_norm=False)

        else:
            # grid_sample feature-map
            feat_map = x_d3
            init_pred = F.interpolate(out_res4, scale_factor=2, mode='bilinear', align_corners=True)
            feat_map = torch.cat([feat_map, init_pred], dim=1)  # (B, 512+5, H, W)
            B, C, H, W = feat_map.shape

            out_res2 = self.out_conv_res2(feat_map.view(B, C, -1))  # (B, 5, N)
            out_res2 = norm_normalize(out_res2)  # (B, 5, N) - normalized
            out_res2 = out_res2.view(B, 5, H, W)

            normal_res2 = quaternion_to_normals(out_res2[:, :4])
            final_out_res2 = torch.cat([normal_res2, out_res2[:, 4:]], dim=1)
            samples_pred_res2 = point_coords_res2 = None

        ################################################################################################################
        # out_res1
        ################################################################################################################

        if mode == 'train':
            # upsampling ... out_res4: [2, 5, 120, 160] -> out_res4_res2: [2, 5, 240, 320]
            out_res2_res1 = F.interpolate(final_out_res2, scale_factor=2, mode='bilinear', align_corners=True)
            B, _, H, W = out_res2_res1.shape

            # samples: [B, 1, N, 2]
            point_coords_res1, rows_int, cols_int = sample_points(out_res2_res1.detach(), gt_norm_mask,
                                                                  sampling_ratio=self.sampling_ratio,
                                                                  beta=self.importance_ratio)


            # grid_sample feature-map
            
            feat_map = x_d4
            init_pred = F.interpolate(out_res2, scale_factor=2, mode='bilinear', align_corners=True)
            feat_map = torch.cat([feat_map, init_pred], dim=1)
            B, C, H, W = feat_map.shape

            out_res1 = self.out_conv_res1(feat_map.view(B, C, -1))
            out_res1 = norm_normalize(out_res1)
            out_res1 = out_res1.view(B, 5, H, W)

            normal_res1 = quaternion_to_normals(out_res1[:, :4])
            final_out_res1 = torch.cat([normal_res1, out_res1[:, 4:]], dim=1)
            samples_pred_res1 = F.grid_sample(final_out_res1, point_coords_res1, mode='bilinear', align_corners=True).squeeze(-2)
            
            rotations_init = out_res1[:, :4]

        else:
            # grid_sample feature-map
            feat_map = x_d4
            init_pred = F.interpolate(out_res2, scale_factor=2, mode='bilinear', align_corners=True)
            feat_map = torch.cat([feat_map, init_pred], dim=1)  # (B, 512+5, H, W)
            B, C, H, W = feat_map.shape

            out_res1 = self.out_conv_res1(feat_map.view(B, C, -1))  # (B, 5, N)
            out_res1 = norm_normalize(out_res1)  # (B, 5, N) - normalized
            out_res1 = out_res1.view(B, 5, H, W)

            normal_res1 = quaternion_to_normals(out_res1[:, :4])
            final_out_res1 = torch.cat([normal_res1, out_res1[:, 4:]], dim=1)
            samples_pred_res1 = point_coords_res1 = None
            rotations_init = out_res1[:, :4]
        

        if mode == "train" and (final_out_res1.isnan().any() or final_out_res2.isnan().any(
            ) or final_out_res4.isnan().any() or samples_pred_res1.isnan().any(
            ) or samples_pred_res2.isnan().any() or point_coords_res2.isnan().any(
            ) or point_coords_res1.isnan().any() or rotations_init.isnan().any()):
            print("NaN detected in normal prediction")
            
        return [final_out_res4, final_out_res2, final_out_res1], \
               [final_out_res4, samples_pred_res2, samples_pred_res1], \
               [None, point_coords_res2, point_coords_res1], \
                rotations_init

