"""HouseCat6D RGB-D benchmark loading and preprocessing."""
import glob
import os
import math
import _pickle as cPickle
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
from torch.utils.data import Dataset
from utils.housecat6d_utils import load_housecat_depth, get_bbox, fill_missing, rgb_add_noise

class HouseCat6DTrainingDataset(Dataset):

    def __init__(self, image_size, sample_num, data_dir, seq_length=-1, img_length=-1, threshold=0.1):
        self.sample_num = sample_num
        self.data_dir = data_dir
        self.img_size = image_size
        self.train_scenes_rgb = glob.glob(os.path.join(self.data_dir, 'scene*', 'rgb'))
        self.train_scenes_rgb.sort()
        self.train_scenes_rgb = self.train_scenes_rgb[:seq_length] if seq_length != -1 else self.train_scenes_rgb[:]
        self.real_img_list = []
        for scene in self.train_scenes_rgb:
            img_paths = glob.glob(os.path.join(scene, '*.png'))
            img_paths.sort()
            img_paths = img_paths[:img_length] if img_length != -1 else img_paths[:]
            for img_path in img_paths:
                self.real_img_list.append(img_path)
        self.xmap = np.array([[i for i in range(1096)] for j in range(852)])
        self.ymap = np.array([[j for i in range(1096)] for j in range(852)])
        self.norm_scale = 1000.0
        self.colorjitter = transforms.ColorJitter(0.4, 0.4, 0.4, 0.3)
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
        self.sym_ids = [1, 2, 7]
        self.reset()
        self.models = {}
        with open(os.path.join(self.data_dir, 'obj_models_small_size_final/objects.pkl'), 'rb') as f:
            self.models.update(cPickle.load(f))
        self.threshold = threshold

    def __len__(self):
        return len(self.real_img_list)

    def reset(self):
        num_real_img = len(self.real_img_list)
        self.img_index = np.arange(num_real_img)
        np.random.shuffle(self.img_index)

    def __getitem__(self, index):
        image_index = self.img_index[index]
        data_dict = self._read_data(image_index)
        assert data_dict is not None
        return data_dict

    def _read_data(self, image_index):
        img_path = self.real_img_list[image_index]
        real_intrinsics = np.loadtxt(str(Path(img_path).parent.parent / 'intrinsics.txt')).reshape(3, 3)
        (cam_fx, cam_fy, cam_cx, cam_cy) = (real_intrinsics[0, 0], real_intrinsics[1, 1], real_intrinsics[0, 2], real_intrinsics[1, 2])
        depth = load_housecat_depth(img_path)
        depth = fill_missing(depth, self.norm_scale, 1)
        with open(_frame_path(img_path, 'labels', '_label.pkl'), 'rb') as f:
            gts = cPickle.load(f)
        num_instance = len(gts['instance_ids'])
        assert len(gts['class_ids']) == len(gts['instance_ids'])
        mask = cv2.imread(_frame_path(img_path, 'instance'))[:, :, 2]
        idx = np.random.randint(0, num_instance)
        cat_id = gts['class_ids'][idx] - 1
        (rmin, rmax, cmin, cmax) = get_bbox(gts['bboxes'][idx], img_width=852, img_length=1096)
        mask = np.equal(mask, gts['instance_ids'][idx])
        mask = np.logical_and(mask, depth > 0)
        model = self.models[gts['model_list'][idx]].astype(np.float32)
        choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]
        if len(choose) <= 0:
            return None
        elif len(choose) <= self.sample_num:
            choose_idx = np.random.choice(np.arange(len(choose)), self.sample_num)
        else:
            choose_idx = np.random.choice(np.arange(len(choose)), self.sample_num, replace=False)
        choose = choose[choose_idx]
        pts2 = depth.copy()[rmin:rmax, cmin:cmax].reshape(-1)[choose] / self.norm_scale
        pts0 = (self.xmap[rmin:rmax, cmin:cmax].reshape(-1)[choose] - cam_cx) * pts2 / cam_fx
        pts1 = (self.ymap[rmin:rmax, cmin:cmax].reshape(-1)[choose] - cam_cy) * pts2 / cam_fy
        pts = np.transpose(np.stack([pts0, pts1, pts2]), (1, 0)).astype(np.float32)
        pts = pts + np.clip(0.001 * np.random.randn(pts.shape[0], 3), -0.005, 0.005)
        rgb = cv2.imread(img_path)[:, :, :3]
        rgb = rgb[:, :, ::-1]
        rgb = rgb[rmin:rmax, cmin:cmax, :]
        rgb = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        rgb = self.colorjitter(Image.fromarray(np.uint8(rgb)))
        rgb = np.array(rgb)
        rgb = rgb_add_noise(rgb)
        rgb = self.transform(rgb)
        crop_w = rmax - rmin
        ratio = self.img_size / crop_w
        col_idx = choose % crop_w
        row_idx = choose // crop_w
        choose = (np.floor(row_idx * ratio) * self.img_size + np.floor(col_idx * ratio)).astype(np.int64)
        translation = gts['translations'][idx].astype(np.float32)
        rotation = gts['rotations'][idx].astype(np.float32)
        size = gts['gt_scales'][idx].astype(np.float32)
        if cat_id in self.sym_ids:
            theta_x = rotation[0, 0] + rotation[2, 2]
            theta_y = rotation[0, 2] - rotation[2, 0]
            r_norm = math.sqrt(theta_x ** 2 + theta_y ** 2)
            s_map = np.array([[theta_x / r_norm, 0.0, -theta_y / r_norm], [0.0, 1.0, 0.0], [theta_y / r_norm, 0.0, theta_x / r_norm]])
            rotation = rotation @ s_map
        qo = (pts - translation[np.newaxis, :]) / (np.linalg.norm(size) + 1e-08) @ rotation
        dis = np.linalg.norm(qo[:, np.newaxis, :] - model[np.newaxis, :, :], axis=2)
        pc_mask = np.min(dis, axis=1)
        pc_mask = pc_mask < self.threshold
        ret_dict = {}
        ret_dict['pts'] = torch.FloatTensor(pts)
        ret_dict['rgb'] = torch.FloatTensor(rgb)
        ret_dict['choose'] = torch.IntTensor(choose).long()
        ret_dict['category_label'] = torch.IntTensor([cat_id]).long()
        ret_dict['translation_label'] = torch.FloatTensor(translation)
        ret_dict['size_label'] = torch.FloatTensor(size)
        ret_dict['rotation_label'] = torch.FloatTensor(rotation)
        ret_dict['pc_mask'] = torch.FloatTensor(pc_mask)
        ret_dict['dataset_id'] = torch.tensor(2).long()
        return ret_dict


def _frame_path(image, kind, suffix=".png"):
    path = Path(image)
    return str(path.parent.parent / kind / (path.stem + suffix))


class HouseCat6DTestDataset:

    def __init__(self, image_size, sample_num, data_dir, split='test', sample_seed=None):
        self.data_dir = data_dir
        self.sample_num = sample_num
        self.img_size = image_size
        self.split = str(split).lower()
        self.sample_seed = None if sample_seed is None else int(sample_seed)
        if self.split not in ('test', 'val'):
            raise ValueError('HouseCat6D evaluation split must be test or val')
        scene_pattern = '{}_scene*'.format(self.split)
        self.test_scenes_rgb = sorted(glob.glob(os.path.join(self.data_dir, scene_pattern, 'rgb')))
        if not self.test_scenes_rgb:
            raise FileNotFoundError('No HouseCat6D {} scenes under {}'.format(scene_pattern, self.data_dir))
        discovered = [img_path for scene in self.test_scenes_rgb for img_path in sorted(glob.glob(os.path.join(scene, '*.png')))]
        self.test_img_list = discovered
        self.xmap = np.array([[i for i in range(1096)] for j in range(852)])
        self.ymap = np.array([[j for i in range(1096)] for j in range(852)])
        self.norm_scale = 1000.0
        self.transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    def __len__(self):
        return len(self.test_img_list)

    def __getitem__(self, index):
        img_path = self.test_img_list[index]
        rng = np.random.RandomState(self.sample_seed + int(index) * 1009) if self.sample_seed is not None else np.random
        with open(_frame_path(img_path, 'labels', '_label.pkl'), 'rb') as f:
            gts = cPickle.load(f)
        mask_path = _frame_path(img_path, 'instance')
        mask = cv2.imread(mask_path)
        assert mask is not None
        mask = mask[:, :, 2]
        num_instance = len(gts['class_ids'])
        rgb = cv2.imread(img_path)[:, :, :3]
        rgb = rgb[:, :, ::-1]
        intrinsics = np.loadtxt(str(Path(img_path).parent.parent / 'intrinsics.txt')).reshape(3, 3)
        (cam_fx, cam_fy, cam_cx, cam_cy) = (intrinsics[0, 0], intrinsics[1, 1], intrinsics[0, 2], intrinsics[1, 2])
        depth = load_housecat_depth(img_path)
        depth = fill_missing(depth, self.norm_scale, 1)
        xmap = self.xmap
        ymap = self.ymap
        pts2 = depth.copy() / self.norm_scale
        pts0 = (xmap - cam_cx) * pts2 / cam_fx
        pts1 = (ymap - cam_cy) * pts2 / cam_fy
        pts = np.transpose(np.stack([pts0, pts1, pts2]), (1, 2, 0)).astype(np.float32)
        all_rgb = []
        all_pts = []
        all_choose = []
        all_cat_ids = []
        flag_instance = torch.zeros(num_instance) == 1
        mask_target = mask.copy().astype(np.float32)
        for j in range(num_instance):
            mask = np.equal(mask_target, gts['instance_ids'][j])
            inst_mask = 255 * mask.astype('uint8')
            mask = inst_mask > 0
            mask = np.logical_and(mask, depth > 0)
            if np.sum(mask) > 16:
                (rmin, rmax, cmin, cmax) = get_bbox(gts['bboxes'][j], img_width=852, img_length=1096)
                choose = mask[rmin:rmax, cmin:cmax].flatten().nonzero()[0]
                if len(choose) <= self.sample_num:
                    choose_idx = rng.choice(len(choose), self.sample_num)
                else:
                    choose_idx = rng.choice(len(choose), self.sample_num, replace=False)
                choose = choose[choose_idx]
                cat_id = gts['class_ids'][j] - 1
                instance_pts = pts[rmin:rmax, cmin:cmax, :].reshape((-1, 3))[choose, :].copy()
                instance_rgb = rgb[rmin:rmax, cmin:cmax, :].copy()
                instance_rgb = cv2.resize(instance_rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                instance_rgb = self.transform(np.array(instance_rgb))
                crop_w = rmax - rmin
                ratio = self.img_size / crop_w
                col_idx = choose % crop_w
                row_idx = choose // crop_w
                choose = (np.floor(row_idx * ratio) * self.img_size + np.floor(col_idx * ratio)).astype(np.int64)
                all_pts.append(torch.FloatTensor(instance_pts))
                all_rgb.append(torch.FloatTensor(instance_rgb))
                all_cat_ids.append(torch.IntTensor([cat_id]).long())
                all_choose.append(torch.IntTensor(choose).long())
                flag_instance[j] = 1
        ret_dict = {}
        RTs = []
        s = np.linalg.norm(gts['gt_scales'], axis=1)
        for each_idx in range(len(gts['rotations'])):
            matrix = np.identity(4)
            matrix[:3, :3] = gts['rotations'][each_idx] * s[each_idx]
            matrix[:3, 3] = gts['translations'][each_idx]
            RTs.append(matrix)
        RTs = np.stack(RTs, 0)
        ret_dict['gt_class_ids'] = torch.tensor(gts['class_ids'])
        ret_dict['gt_bboxes'] = torch.tensor(gts['bboxes'])
        ret_dict['gt_RTs'] = torch.tensor(RTs)
        ret_dict['gt_scales'] = torch.tensor(gts['gt_scales'] / s[:, np.newaxis])
        ret_dict['index'] = index
        if len(all_pts) == 0:
            ret_dict['pred_class_ids'] = torch.tensor(gts['class_ids'])[:0]
            ret_dict['pred_bboxes'] = torch.tensor(gts['bboxes'])[:0]
            ret_dict['pred_scores'] = torch.empty(0, dtype=torch.float32)
        else:
            ret_dict['choose'] = torch.stack(all_choose)
            ret_dict['pts'] = torch.stack(all_pts)
            ret_dict['rgb'] = torch.stack(all_rgb)
            ret_dict['category_label'] = torch.stack(all_cat_ids).squeeze(1)
            ret_dict['pred_class_ids'] = torch.tensor(gts['class_ids'])[flag_instance == 1]
            ret_dict['pred_bboxes'] = torch.tensor(gts['bboxes'])[flag_instance == 1]
            ret_dict['pred_scores'] = torch.tensor(np.ones_like(np.array(gts['class_ids']), np.float32))[flag_instance == 1]
        ret_dict['dataset_id'] = torch.tensor(gts['class_ids']).long()
        return ret_dict
