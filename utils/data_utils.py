import os
from pathlib import Path
import torch
import cv2
import numpy as np

def generate_augmentation(batchsize, device):
    delta_t = torch.rand(batchsize, 1, 3).to(device)
    delta_t = delta_t.uniform_(-0.02, 0.02)
    angle_r = torch.randn(batchsize, 3)
    angle_r.uniform_(-20, 20)
    angle_r = angle_r / 180 * torch.pi
    delta_r_x = torch.eye(3).unsqueeze(0).repeat(batchsize, 1, 1)
    delta_r_y = torch.eye(3).unsqueeze(0).repeat(batchsize, 1, 1)
    delta_r_z = torch.eye(3).unsqueeze(0).repeat(batchsize, 1, 1)
    delta_r_x[:, 1, 1] = torch.cos(angle_r[:, 0])
    delta_r_x[:, 1, 2] = -torch.sin(angle_r[:, 0])
    delta_r_x[:, 2, 1] = torch.sin(angle_r[:, 0])
    delta_r_x[:, 2, 2] = torch.cos(angle_r[:, 0])
    delta_r_y[:, 0, 0] = torch.cos(angle_r[:, 1])
    delta_r_y[:, 0, 2] = torch.sin(angle_r[:, 1])
    delta_r_y[:, 2, 0] = -torch.sin(angle_r[:, 1])
    delta_r_y[:, 2, 2] = torch.cos(angle_r[:, 1])
    delta_r_z[:, 0, 0] = torch.cos(angle_r[:, 2])
    delta_r_z[:, 0, 1] = -torch.sin(angle_r[:, 2])
    delta_r_z[:, 1, 0] = torch.sin(angle_r[:, 2])
    delta_r_z[:, 1, 1] = torch.cos(angle_r[:, 2])
    delta_r = torch.bmm(torch.bmm(delta_r_x, delta_r_y), delta_r_z).to(device)
    delta_s = torch.rand(batchsize, 1).to(device)
    delta_s = delta_s.uniform_(0.8, 1.2)
    return (delta_r, delta_t, delta_s)

def rand_range(rng, lo, hi):
    return rng.rand() * (hi - lo) + lo

def gaussian_noise(rng, img, sigma):
    img = img + rng.randn(*img.shape) * sigma
    img = np.clip(img, 0, 255).astype('uint8')
    return img

def linear_motion_blur(img, angle, length):
    rad = np.deg2rad(angle)
    dx = np.cos(rad)
    dy = np.sin(rad)
    a = int(max(list(map(abs, (dx, dy)))) * length * 2)
    if a <= 0:
        return img
    kern = np.zeros((a, a))
    (cx, cy) = (a // 2, a // 2)
    (dx, dy) = list(map(int, (dx * length + cx, dy * length + cy)))
    cv2.line(kern, (cx, cy), (dx, dy), 1.0)
    s = kern.sum()
    if s == 0:
        kern[cx, cy] = 1.0
    else:
        kern /= s
    return cv2.filter2D(img, -1, kern)

def rgb_add_noise(img):
    rng = np.random
    if rng.rand() > 0:
        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.uint16)
        hsv_img[:, :, 1] = hsv_img[:, :, 1] * rand_range(rng, 1.25, 1.45)
        hsv_img[:, :, 2] = hsv_img[:, :, 2] * rand_range(rng, 1.15, 1.35)
        hsv_img[:, :, 1] = np.clip(hsv_img[:, :, 1], 0, 255)
        hsv_img[:, :, 2] = np.clip(hsv_img[:, :, 2], 0, 255)
        img = cv2.cvtColor(hsv_img.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.rand() > 0.8:
        kernel = -np.ones((3, 3))
        kernel[1, 1] = rng.rand() * 3 + 9
        kernel /= kernel.sum()
        img = cv2.filter2D(img, -1, kernel)
    if rng.rand() > 0.8:
        r_angle = int(rng.rand() * 360)
        r_len = int(rng.rand() * 15) + 1
        img = linear_motion_blur(img, r_angle, r_len)
    if rng.rand() > 0.8:
        if rng.rand() > 0.2:
            img = cv2.GaussianBlur(img, (3, 3), rng.rand())
        else:
            img = cv2.GaussianBlur(img, (5, 5), rng.rand())
    if rng.rand() > 0.2:
        img = gaussian_noise(rng, img, rng.randint(15))
    else:
        img = gaussian_noise(rng, img, rng.randint(25))
    if rng.rand() > 0.8:
        img = img + np.random.normal(loc=0.0, scale=7.0, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)

def load_depth(img_path):
    depth_path = img_path + '_depth.png'
    depth = cv2.imread(depth_path, -1)
    if len(depth.shape) == 3:
        depth16 = depth[:, :, 1] * 256 + depth[:, :, 2]
        depth16 = np.where(depth16 == 32001, 0, depth16)
        depth16 = depth16.astype(np.uint16)
    elif len(depth.shape) == 2 and depth.dtype == 'uint16':
        depth16 = depth
    else:
        assert False, '[ Error ]: Unsupported depth type.'
    return depth16

def load_composed_depth(img_path):
    image = Path(img_path)
    camera = image.parents[2]
    depth = camera.parent / 'camera_full_depths' / image.relative_to(camera)
    depth_path = str(depth) + '_composed.png'
    if os.path.exists(depth_path):
        depth = cv2.imread(depth_path, -1)
        if len(depth.shape) == 3:
            depth16 = depth[:, :, 1] * 256 + depth[:, :, 2]
            depth16 = np.where(depth16 == 32001, 0, depth16)
            depth16 = depth16.astype(np.uint16)
        elif len(depth.shape) == 2 and depth.dtype == 'uint16':
            depth16 = depth
        else:
            assert False, '[ Error ]: Unsupported depth type.'
        return depth16
    else:
        print('warning: No data')
        return None

def get_bbox(bbox):
    (y1, x1, y2, x2) = bbox
    img_width = 480
    img_length = 640
    window_size = (max(y2 - y1, x2 - x1) // 40 + 1) * 40
    window_size = min(window_size, 440)
    center = [(y1 + y2) // 2, (x1 + x2) // 2]
    rmin = center[0] - int(window_size / 2)
    rmax = center[0] + int(window_size / 2)
    cmin = center[1] - int(window_size / 2)
    cmax = center[1] + int(window_size / 2)
    if rmin < 0:
        delt = -rmin
        rmin = 0
        rmax += delt
    if cmin < 0:
        delt = -cmin
        cmin = 0
        cmax += delt
    if rmax > img_width:
        delt = rmax - img_width
        rmax = img_width
        rmin -= delt
    if cmax > img_length:
        delt = cmax - img_length
        cmax = img_length
        cmin -= delt
    return (rmin, rmax, cmin, cmax)
FULL_KERNEL_5 = np.ones((5, 5), np.uint8)
FULL_KERNEL_9 = np.ones((9, 9), np.uint8)
CROSS_KERNEL_3 = np.asarray([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
CROSS_KERNEL_5 = np.asarray([[0, 0, 1, 0, 0], [0, 0, 1, 0, 0], [1, 1, 1, 1, 1], [0, 0, 1, 0, 0], [0, 0, 1, 0, 0]], dtype=np.uint8)
CROSS_KERNEL_7 = np.asarray([[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]], dtype=np.uint8)

def fill_in_multiscale(depth_map, max_depth=8.0, dilation_kernel_far=CROSS_KERNEL_3, dilation_kernel_med=CROSS_KERNEL_5, dilation_kernel_near=CROSS_KERNEL_7):
    depths_in = np.float32(depth_map)
    valid_pixels_near = (depths_in > 0.01) & (depths_in <= 1.0)
    valid_pixels_med = (depths_in > 1.0) & (depths_in <= 2.0)
    valid_pixels_far = depths_in > 2.0
    s1_inverted_depths = np.copy(depths_in)
    valid_pixels = s1_inverted_depths > 0.01
    s1_inverted_depths[valid_pixels] = max_depth - s1_inverted_depths[valid_pixels]
    dilated_far = cv2.dilate(np.multiply(s1_inverted_depths, valid_pixels_far), dilation_kernel_far)
    dilated_med = cv2.dilate(np.multiply(s1_inverted_depths, valid_pixels_med), dilation_kernel_med)
    dilated_near = cv2.dilate(np.multiply(s1_inverted_depths, valid_pixels_near), dilation_kernel_near)
    valid_pixels_near = dilated_near > 0.01
    valid_pixels_med = dilated_med > 0.01
    valid_pixels_far = dilated_far > 0.01
    s2_dilated_depths = np.copy(s1_inverted_depths)
    s2_dilated_depths[valid_pixels_far] = dilated_far[valid_pixels_far]
    s2_dilated_depths[valid_pixels_med] = dilated_med[valid_pixels_med]
    s2_dilated_depths[valid_pixels_near] = dilated_near[valid_pixels_near]
    s3_closed_depths = cv2.morphologyEx(s2_dilated_depths, cv2.MORPH_CLOSE, FULL_KERNEL_5)
    s4_blurred_depths = np.copy(s3_closed_depths)
    blurred = cv2.medianBlur(s3_closed_depths, 5)
    valid_pixels = s3_closed_depths > 0.01
    s4_blurred_depths[valid_pixels] = blurred[valid_pixels]
    top_mask = np.ones(depths_in.shape, dtype=np.bool_)
    for pixel_col_idx in range(s4_blurred_depths.shape[1]):
        pixel_col = s4_blurred_depths[:, pixel_col_idx]
        top_pixel_row = np.argmax(pixel_col > 0.01)
        top_mask[0:top_pixel_row, pixel_col_idx] = False
    valid_pixels = s4_blurred_depths > 0.01
    empty_pixels = ~valid_pixels & top_mask
    dilated = cv2.dilate(s4_blurred_depths, FULL_KERNEL_9)
    s5_dilated_depths = np.copy(s4_blurred_depths)
    s5_dilated_depths[empty_pixels] = dilated[empty_pixels]
    s6_extended_depths = np.copy(s5_dilated_depths)
    top_mask = np.ones(s5_dilated_depths.shape, dtype=np.bool_)
    top_row_pixels = np.argmax(s5_dilated_depths > 0.01, axis=0)
    for pixel_col_idx in range(s5_dilated_depths.shape[1]):
        top_mask[0:top_row_pixels[pixel_col_idx], pixel_col_idx] = False
    s7_blurred_depths = np.copy(s6_extended_depths)
    for i in range(6):
        empty_pixels = (s7_blurred_depths < 0.01) & top_mask
        dilated = cv2.dilate(s7_blurred_depths, FULL_KERNEL_5)
        s7_blurred_depths[empty_pixels] = dilated[empty_pixels]
    blurred = cv2.medianBlur(s7_blurred_depths, 5)
    valid_pixels = (s7_blurred_depths > 0.01) & top_mask
    s7_blurred_depths[valid_pixels] = blurred[valid_pixels]
    blurred = cv2.bilateralFilter(s7_blurred_depths, 5, 0.5, 2.0)
    s7_blurred_depths[valid_pixels] = blurred[valid_pixels]
    s8_inverted_depths = np.copy(s7_blurred_depths)
    valid_pixels = np.where(s8_inverted_depths > 0.01)
    s8_inverted_depths[valid_pixels] = max_depth - s8_inverted_depths[valid_pixels]
    return s8_inverted_depths


def fill_missing(dpt, cam_scale, scale_2_80m):
    projected_depth = dpt / cam_scale * scale_2_80m
    final_depth = fill_in_multiscale(projected_depth, max_depth=3.0)
    return final_depth / scale_2_80m * cam_scale
